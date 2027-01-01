"""Geometry objects: kinds, entity listings, evaluation, rasterisation (numpy or cupy via ``xp``) and outlines.
Coordinates are physical [m] with the origin at the physical-domain corner (polar / spherical domains: at the polar
origin, DomainMap); masks test cell centres (mapped ones on such domains: rasterize_mapped). 3D models
(spec v2 size_z) extrude the 2D kinds along an axis over z0..z1, optionally tapered (Z_PARAM_NAMES), and add box /
cylinder_z / sphere; every 3D object is rasterised as xy cross-sections per z cell (_section). An array resolves into
moved copies of its base (extra resolved shapes named '<array>[i,j]', is_array_copy), OR-ed like a union; an array of
varying copies into a union of shapes evaluated for each copy index (_varied_copies); a printed object
(model.lithography) into a union of polygons. A selection reaches an object inside a composite as
'<composite>.<part>' (object_parts, _part_shape)."""
import itertools
import math
import os
from dataclasses import dataclass

import numpy as np

from ..core.backend import to_host
from ..core.constants import LUMPED_PORT_SHEET, PEC_SHEET, RESISTIVE_SHEET, SHEET_KINDS
from ..core.metric import ANGLE_WRAPS, AXIS_ANGLE_SNAP, CARTESIAN, Coordinates, from_cartesian, to_cartesian
from .curve_chords import (LEAST_ERROR, OFF_ORIGIN, corner_at, distance_from_chords, place_chords, refuse_many_chords,
                           rotation_count)
from .expressions import ExpressionError, definition_texts, error_message, evaluate_scalar, referenced_names
from .schema import Param, resolve_values, short_repr
from .spec import PART_SEPARATOR, outer_faces

AXIS_TOLERANCE = 1e-6   # relative to max(size_x, size_y): tolerance for "line is horizontal / vertical"
_RADIUS_SLACK = 1e-9    # relative: a rounded_rectangle radius this far above half its shorter side is clamped to it
# 3D-only params of the 2D kinds (and of arrays): must stay unset (z_param_set False) in 2D models
Z_PARAM_NAMES = ('z0', 'z1', 'z', 'axis', 'sidewall_angle', 'nz', 'pitch_z')
_UNSET_3D_VALUES = {'axis': 'z', 'sidewall_angle': 0.0, 'nz': 1}   # values of Z_PARAM_NAMES that mean unset besides None
PRINTED_KIND = 'printed'   # lithography of its inputs: resolved into the union of the printed polygons
VARIED_KIND = 'varied_array'   # copies whose settings are expressions of COPY_INDICES: resolved into a union of them
COPY_INDICES = ('i', 'j', 'k')
VARIED_MAX_COPIES = 20_000     # each may be evaluated on its own
UNION_KINDS = ('union', 'array')   # composites whose mask is the OR of their (resolved) inputs
ARRAY_MAX_COPIES = 200_000         # copies of one array (each is a resolved shape)
_BUCKETED_COPIES = 8               # arrays and unions of at least this many inputs test each only near its points
# plain kinds whose rasterize test broadcasts (n, 1) x-centres against (1, m) y-centres (rasterize_window): only the
# bool result and one float array are window-sized (full broadcast_to operands made 3-4 float64 window temporaries)
_SEPARABLE_KINDS = ('rectangle', 'box', 'rounded_rectangle', 'circle', 'cylinder_z', 'sphere', 'ellipse', 'cad_solid')
_PLANE_AXES = {'z': ('x', 'y'), 'x': ('y', 'z'), 'y': ('x', 'z')}   # extrusion axis -> model axes of the shape's (x, y)
# smooth closed curves: resolved into their sampled polygon (values 'points'; the spec's points in 'control_points'),
# so every polygon consumer (masks, outlines, meshers, gmsh, prisms, fab layouts) takes them unchanged
SPLINE_KIND = 'spline'
POLAR_CURVE_KIND = 'polar_curve'   # radius r(phi) from a formula about a centre
SAMPLED_KINDS = (SPLINE_KIND, POLAR_CURVE_KIND)   # also hold values['curvature_radius'], the smallest one [m]
POLYGON_KINDS = ('polygon', *SAMPLED_KINDS)   # resolved values['points'] = the closed polygon (implicitly closed)
_ARC_SAGITTA = 1e-4          # x radius: distance of a rounded polygon corner from the chords of values['points']
_FLAT_CORNER = 1e-7          # rad: a polygon corner that turns less has no arc
SPLINE_CURVES = ('through_points', 'b_spline')
SPLINE_MAX_VERTICES = 2048   # sampled vertices of one spline at most (the O(n^2) crossing tests of the meshers)
POLAR_CURVE_SEGMENTS = 720   # default chords of a polar curve: 9.5e-6 r off a circle
POLAR_CURVE_MOST = 4096      # chords
_POLAR_LEAST = 8             # chords
_POLAR_SAMPLES = 16384       # of one turn, to find the shape of r(phi) ..
_POLAR_LEAST_SAMPLES = 1024  # .. and of each part that repeats
_POLAR_PROBES = np.array([0.29, 0.5, 0.71])   # of each chord's step of phi: where its distance is measured
_POLAR_SEAM = 1e-6           # of a part: distance at which a corner at phi = 0 is looked for
_SPLINE_STARTS = 16          # first samples per span of a spline with a tolerance
_POLAR_JUMP = 1e-6           # x mean radius: |r(2 pi) - r(0)| above it is a jump
_POLAR_MISSED = 0.1          # x (largest - smallest radius): chords further off the curve miss its shape


def plane_axes(axis) -> tuple:
    """Model axes ('x' | 'y' | 'z', 'x' | 'y' | 'z') of a prism's (x, y) for extrusion axis 'z' | 'x' | 'y'."""
    return _PLANE_AXES[axis]


def z_param_set(name, value) -> bool:
    """True when a Z_PARAM_NAMES param holds a value only 3D models may have (None, axis 'z' and sidewall_angle 0
    count as unset)."""
    return value is not None and not (name in _UNSET_3D_VALUES and value == _UNSET_3D_VALUES[name])


@dataclass(frozen=True)
class GeometryKind:
    """A geometry object kind: entity kind, params and the description describe('geometry') shows."""
    name: str
    label: str
    entity_kind: str          # 'domain' | 'point' | 'line' | 'sheet' (zero-thickness planes: no selection kind)
    params: tuple = ()        # Param, in display order
    composite: bool = False   # boolean combination of other domain objects
    description: str = ''
    summary: str = ''         # GUI Add geometry menu tooltip; '' -> none
    dimensions: tuple = (2, 3)   # model dimensions the kind is allowed in (box / cylinder_z / sphere: (3,))


def _length(name, default, label, help_text, tip, positive=False, visible_if=()):
    return Param(name=name, kind='float', default=default, label=label, unit='m', help=help_text, tip=tip,
                 min=0.0 if positive else None, min_exclusive=positive, visible_if=visible_if)


# description sentences shared by several kinds (origin, masks and extrusion: describe's geometry notes)
_CONSUMES_INPUTS = "Inputs (domain objects, composites included) are consumed: selections name them '<composite>.<input>'."
_TIP_FROM_ORIGIN = 'measured from the lower-left corner of the simulated region'   # GUI tips
_TIP_CENTRE_X = f'x of the centre, {_TIP_FROM_ORIGIN}.'
_TIP_CENTRE_Y = f'y of the centre, {_TIP_FROM_ORIGIN}.'

_COMPOSITE_INPUTS = Param(name='inputs', kind='names', default=(), label='Input objects', ref_kind='geometry',
                          help='Domain objects combined by this operation (at least one); each is consumed.',
                          tip='Objects combined by this operation.\n\n'
                              'Each then belongs to this object only and cannot be used in another combination. '
                              'Selections list it as a part of this object.')

_ONLY_3D = '3D models only (null in 2D).'
_TIP_ONLY_3D = 'Used only when the model is 3D.'
# extrusion of the 2D domain kinds (prisms in 3D): interval along the axis (None = the full height, PML included,
# axis z only), the axis and the taper; the rules are describe's geometry note '3D extrusion'
_PRISM_3D_PARAMS = (
    Param(name='z0', kind='float', default=None, label='Extrusion start', unit='m', optional=True,
          help='Lower end of the extrusion along axis; null = the domain bottom (full height, PML included; axis z '
               'only). ' + _ONLY_3D,
          tip="Where the object starts along its extrusion axis: its lowest height for the usual z axis.\n\n"
              "Leave empty to start at the bottom of the simulated region (z axis only). " + _TIP_ONLY_3D),
    Param(name='z1', kind='float', default=None, label='Extrusion end', unit='m', optional=True,
          help='Upper end of the extrusion along axis; null = the domain top (axis z only). ' + _ONLY_3D,
          tip="Where the object ends along its extrusion axis: its highest height for the usual z axis.\n\n"
              "Leave empty to reach the top of the simulated region (z axis only). " + _TIP_ONLY_3D),
    Param(name='axis', kind='choice', default='z', label='Extrusion axis', choices=('z', 'x', 'y'),
          choice_labels=(('z', 'z (shape in the x-y plane)'), ('x', 'x (shape in the y-z plane)'),
                         ('y', 'y (shape in the x-z plane)')),
          help="Extrusion axis; 'x' / 'y' read the shape's (x, y) as (y, z) / (x, z) and need z0 and z1. 3D models "
               "only ('z' in 2D).",
          tip="Direction the shape is extruded along.\n\n"
              "- z: the shape is drawn in the x-y plane (the usual case)\n"
              "- x or y: the shape's x and y are read as y, z (axis x) or x, z (axis y), and Extrusion start / "
              "end give its ends along that axis; both must be set\n\n"
              "A circle along x or y is a cylinder lying on its side. " + _TIP_ONLY_3D),
    Param(name='sidewall_angle', kind='float', default=0.0, label='Sidewall angle', unit='deg',
          help='Side-wall tilt from the axis, -90 < angle < 90: positive narrows the shape toward z1, negative widens '
               'it; needs z0 and z1. 3D models only (0 in 2D).',
          tip="Tilt of the side walls away from the extrusion axis.\n\n"
              "0 gives straight walls. A positive angle makes the object narrower toward Extrusion end (an etched "
              "ridge, a taper), a negative one wider. The shape as entered sits at Extrusion start.\n\n"
              "Needs Extrusion start and end set. " + _TIP_ONLY_3D))
_PLANE_Z = Param(name='z', kind='float', default=None, label='z', unit='m', optional=True,
                 help='Height of the point / the plane holding the line; null = mid-height. ' + _ONLY_3D,
                 tip='Height above the bottom of the simulated region.\n\nLeave empty for mid-height. '
                     + _TIP_ONLY_3D)
_TIP_CENTRE_Z = 'Height of the centre above the bottom of the simulated region.'
_SHEET_RECTANGLE = (('shape', ('rectangle',)),)   # visible_if of a sheet's rectangle corners
_SHEET_PLANE_RTOL = 1e-9   # a z cut this close (relative) to a horizontal sheet's plane shows its polygon


def _chord_tolerance(default_text, default_tip, most):
    return Param(name='tolerance', kind='float', default=None, label='Chord tolerance', unit='m', optional=True,
                 min=0.0, min_exclusive=True,
                 help='Largest distance between the curve and its straight chords: as few chords as keep within it, many '
                      f'where the curve bends and few where it is straight (more than {most} are an error). null = '
                      f'{default_text}.',
                 tip='How closely straight pieces follow the curve; their number then follows from this distance, with '
                     f'more of them where the curve bends.\n\n{default_tip}')


GEOMETRY_KINDS = {kind.name: kind for kind in (
    GeometryKind('rectangle', 'Rectangle', 'domain', (
        _length('x0', 1.5e-6, 'Corner 1, x', 'x of one corner (corners in any order).',
                f'x of one corner, {_TIP_FROM_ORIGIN}.\n\nAny two opposite corners work, in any order.'),
        _length('y0', 1.5e-6, 'Corner 1, y', 'y of the same corner as x0.',
                "y of the same corner as 'Corner 1, x'."),
        _length('x1', 2.5e-6, 'Corner 2, x', 'x of the opposite corner.',
                'x of the opposite corner.'),
        _length('y1', 2.5e-6, 'Corner 2, y', 'y of the opposite corner.',
                'y of the opposite corner.'), *_PRISM_3D_PARAMS),
        summary='Rectangle aligned with the x and y axes, given by two opposite corners.',
        description='Axis-aligned rectangle (domain object) between two opposite corners, half-open [x0, x1) x [y0, '
                    'y1) (corners sorted).'),
    GeometryKind('rounded_rectangle', 'Rounded rectangle', 'domain', (
        _length('x0', 1.5e-6, 'Corner 1, x', 'x of one corner of the enclosing rectangle (corners in any order).',
                f'x of one corner of the enclosing rectangle, {_TIP_FROM_ORIGIN}.\n\nAny two opposite corners work, '
                'in any order.'),
        _length('y0', 1.5e-6, 'Corner 1, y', 'y of the same corner as x0.',
                "y of the same corner as 'Corner 1, x'."),
        _length('x1', 2.5e-6, 'Corner 2, x', 'x of the opposite corner.',
                'x of the opposite corner.'),
        _length('y1', 2.5e-6, 'Corner 2, y', 'y of the opposite corner.',
                'y of the opposite corner.'),
        Param(name='r', kind='float', default=0.1e-6, label='Corner radius', unit='m', min=0.0,
              help='Radius of the four quarter-circle corners, <= half the shorter side (0 = a plain rectangle; half '
                   'the shorter side = a stadium).',
              tip='Radius of the rounded corners.\n\n0 gives sharp corners; at most half the shorter side, which '
                  'makes the short ends fully round.'),
        *_PRISM_3D_PARAMS),
        summary='Rectangle aligned with the x and y axes with quarter-circle rounded corners.',
        description='Axis-aligned rectangle (domain object) between two opposite corners with its corners rounded to '
                    'quarter circles of radius r (a union of two rectangles and four circles). Triangle meshes follow '
                    'the arcs exactly (P2 curved edges); gmsh tetrahedra export an untapered prism (any axis) as two '
                    'boxes and four cylinders and a taper as a ruled loft, unless the taper closes the corner radius '
                    'before the far end (then tagged per element).'),
    GeometryKind('circle', 'Circle', 'domain', (
        _length('cx', 2e-6, 'Centre x', 'x of the centre.', _TIP_CENTRE_X),
        _length('cy', 2e-6, 'Centre y', 'y of the centre.', _TIP_CENTRE_Y),
        _length('r', 0.5e-6, 'Radius', 'Radius.',
                'Radius of the circle, greater than 0.', positive=True), *_PRISM_3D_PARAMS),
        summary='Circle given by its centre and radius.',
        description='Circle (domain object) of radius r around (cx, cy), closed.'),
    GeometryKind('ellipse', 'Ellipse', 'domain', (
        _length('cx', 2e-6, 'Centre x', 'x of the centre.', _TIP_CENTRE_X),
        _length('cy', 2e-6, 'Centre y', 'y of the centre.', _TIP_CENTRE_Y),
        _length('a', 0.8e-6, 'First semi-axis', 'Semi-axis along +x before the rotation.',
                "Half the length of the first axis, which lies along +x when 'Rotation' is 0.", positive=True),
        _length('b', 0.4e-6, 'Second semi-axis', 'Semi-axis along +y before the rotation.',
                'Half the length of the second axis, at right angles to the first.', positive=True),
        Param(name='angle', kind='float', default=0.0, label='Rotation', unit='deg',
              help='Rotation of semi-axis a about the centre, counter-clockwise from +x.',
              tip='Counter-clockwise rotation of the first semi-axis away from the +x direction.'),
        *_PRISM_3D_PARAMS),
        summary='Ellipse given by its centre, two semi-axes and a rotation.',
        description='Ellipse (domain object) with semi-axes a and b about (cx, cy), closed.'),
    GeometryKind('polygon', 'Polygon', 'domain', (
        Param(name='points', kind='points', default=((1.5e-6, 1.5e-6), (2.5e-6, 1.5e-6), (2e-6, 2.5e-6)),
              label='Vertices', unit='m',
              help='Vertices [(x, y), ...]: at least 3, not all on one line; implicitly closed.',
              tip='Corner points as x, y pairs separated by semicolons: at least 3, not all on one line.\n\n'
                  'The last point connects back to the first. Overlapping parts of a self-crossing polygon become '
                  'holes.'), *_PRISM_3D_PARAMS,
        Param(name='corner_radius', kind='float', default=0.0, label='Corner radius', unit='m', min=0.0,
              help='Radius of the circular arc that rounds every corner, inward and outward ones; the arc touches both '
                   'edges, so it takes r tan(a / 2) of each (a = turning angle at the corner, 90 deg: r). 0 = sharp. A '
                   'radius whose arcs do not fit on an edge is an error that gives the largest one.',
              tip='Rounds every corner with a circular arc of this radius, inside corners too.\n\n0 gives sharp '
                  'corners. If the radius is too large for an edge, a message says how large it can be.'),
        Param(name='corner_radii', kind='float_list', default=(), label='Radius per corner', unit='m', min=0.0,
              help='One radius per vertex, in the order of points (0 = this corner stays sharp), in place of '
                   'corner_radius; empty = corner_radius everywhere.',
              tip='To give corners different radii: one number per corner point, in the same order, separated by '
                  "commas. 0 keeps a corner sharp.\n\nLeave empty to use 'Corner radius' for all corners.")),
        summary='Closed shape through a list of corner points, with sharp or rounded corners.',
        description='Polygon (domain object) through its vertices, even-odd fill rule (overlapping parts of a '
                    'self-intersecting polygon are holes), half-open like rectangles (a centre on a left / bottom '
                    'edge is inside, on a right / top edge outside). corner_radius / corner_radii round its corners '
                    'with exact arcs: triangle meshes follow them with curved edges and gmsh gets true circle arcs, '
                    "tapered prisms included (the radius grows or shrinks with the taper); cell tests, box grids and "
                    f"layout files take chords within {_ARC_SAGITTA:g} radius of them. This is a drawn radius; the "
                    "'printed' kind instead rounds what a lithography blur rounds, by an amount that follows from the "
                    "blur and the shape, and gives a polygon."),
    GeometryKind(SPLINE_KIND, 'Smooth closed curve', 'domain', (
        Param(name='points', kind='points',
              default=((1.5e-6, 1.5e-6), (2.5e-6, 1.6e-6), (2.4e-6, 2.5e-6), (1.6e-6, 2.3e-6)),
              label='Points', unit='m',
              help="Points [(x, y), ...]: at least 3, not all on one line, no point equal to the next (the last "
                   "connects back to the first). curve 'through_points': the curve passes through them; 'b_spline': "
                   "control points that pull the curve (it passes inside their polygon).",
              tip='Points as x, y pairs separated by semicolons: at least 3, not all on one line, no point repeated '
                  'right after itself.\n\nThe curve closes back to the first point.'),
        Param(name='curve', kind='choice', default='through_points', label='Curve type', choices=SPLINE_CURVES,
              choice_labels=(('through_points', 'Through the points (Catmull-Rom)'),
                             ('b_spline', 'Pulled by control points (B-spline)')),
              help="'through_points': closed centripetal Catmull-Rom spline through the points (tangent-continuous, "
                   "no cusps or loops within a span); 'b_spline': closed uniform cubic B-spline of the control "
                   "points (curvature-continuous, inside the convex hull of every 4 consecutive points).",
              tip='- Through the points: the curve passes through every point.\n'
                  '- Pulled by control points: a smoother curve that is pulled toward the points without passing '
                  'through them.'),
        Param(name='segments', kind='int', default=16, label='Chords per span', unit='1', min=2.0,
              help='Straight chords per span between consecutive points: the curve is this polygon everywhere (cell '
                   'tests, outlines, triangle and tetrahedron meshes, gmsh, fab layouts); every chord end is a mesh '
                   'vertex. Chord sagitta ~ L^2 / (8 R segments^2) for a span of length L [m] and curvature radius R '
                   f'[m]. At most {SPLINE_MAX_VERTICES} vertices per curve (points x segments).',
              tip='How finely the smooth curve is followed: each piece between two points becomes this many straight '
                  'chords.\n\nMore chords follow the curve more closely but put more mesh nodes on it.'),
        _chord_tolerance('segments chords in every span, which is uneven where spans differ in length or bend',
                         "Leave empty to use 'Chords per span'.", SPLINE_MAX_VERTICES),
        *_PRISM_3D_PARAMS),
        summary='Smooth closed curve through (or pulled by) a list of points.',
        description="Smooth closed curve (domain object): a closed centripetal Catmull-Rom spline through the points "
                    "(curve 'through_points') or a closed uniform cubic B-spline of control points ('b_spline'), "
                    "sampled into a polygon of 'segments' chords per span, or by 'tolerance'. Every consumer uses that "
                    "polygon: cell "
                    "tests (even-odd, half-open like polygon), outlines, the triangle mesher and gmsh (straight "
                    "element edges on the chords, no curved elements), 3D prisms and tapers, fab layouts. Auto mesh "
                    "sizes use its smallest curvature radius at the samples like a circle's radius."),
    GeometryKind(POLAR_CURVE_KIND, 'Curve r(phi)', 'domain', (
        _length('cx', 2e-6, 'Centre x', 'x of the point phi turns about.', _TIP_CENTRE_X),
        _length('cy', 2e-6, 'Centre y', 'y of the point phi turns about.', _TIP_CENTRE_Y),
        Param(name='r', kind='expression', default='0.5e-6*(1 + 0.05*cos(8*phi))', label='Radius r(phi)', unit='m',
              variables=('phi',),
              help='Distance from the centre to the outline as an expression of phi [rad], the angle '
                   'counter-clockwise from +x (before the rotation), 0 <= phi <= 2 pi, and of parameters: finite, '
                   'greater than 0 and equal at 0 and 2 pi (whole numbers of periods), else an error. With '
                   "parameters R0, depth and n: 'R0*(1 + depth*cos(n*phi))' has n dents, all of which a sweep can "
                   'vary. In this expression phi is the angle also where a parameter has that name.',
              tip='Distance from the centre to the outline, as a formula of the angle phi in radians '
                  '(counter-clockwise from +x) and the parameters of the model.\n\n'
                  'Example: R0*(1 + depth*cos(n*phi)) is a disk with n dents. The value must be greater than 0 '
                  'everywhere and the same at 0 and 2 pi, so n must be a whole number.'),
        Param(name='angle', kind='float', default=0.0, label='Rotation', unit='deg',
              help='Rotation of the shape about the centre, counter-clockwise: phi = 0 points this far from +x.',
              tip='Counter-clockwise rotation of the whole shape about its centre.'),
        Param(name='segments', kind='int', default=POLAR_CURVE_SEGMENTS, label='Chords', unit='1', min=8.0,
              max=4096.0,
              help='Straight chords round the curve, their ends on the curve and on every corner of it: the shape is '
                   'this polygon everywhere (cell tests, outlines, triangle and tetrahedron meshes, gmsh, fab '
                   'layouts), and every chord end is a mesh node. The chords are short where the curve bends and long '
                   'where it is straight, so that all leave it by about the same distance; a circle gets equal ones, '
                   'which leave it by pi^2 / (2 segments^2) of its radius (720: 9.5e-6 r). A curve that repeats '
                   'n times in one turn gets the same chords in each n-th part, so their number is rounded up to a '
                   'multiple of n; straight sides take fewer. Validation states the number and the largest distance. '
                   'Too few for the shape are an error.',
              tip='Number of straight pieces that follow the curve, placed closer together where it bends.\n\n'
                  '- More follow it more closely; the check of the model says how far they leave it.\n'
                  '- On triangle and tetrahedron meshes each piece ends in a node, so more pieces also mean smaller '
                  'elements at the outline.'),
        _chord_tolerance('segments sets their number', "Leave empty to use the number of 'Chords'.", POLAR_CURVE_MOST),
        *_PRISM_3D_PARAMS),
        summary='Closed shape whose distance from a centre is a formula of the angle (a disk with dents, a gear).',
        description="Closed shape (domain object) with the radius r(phi) about (cx, cy), sampled into a polygon of "
                    "straight chords that all leave the curve by about the same distance: 'segments' of them, or as "
                    "many as 'tolerance' takes. Depth, steepness and number of dents are then parameters that a sweep "
                    "can vary. A ring of steep dents with a duty (share of the pitch that is raised) is "
                    "'R0*(1 + depth*tanh(s*(cos(n*phi) - cos(pi*duty))))', with vertical walls "
                    "'R0*(1 + depth*(cos(n*phi) > cos(pi*duty)))'. Every consumer uses that polygon, as for a "
                    "spline: cell tests (even-odd, half-open like polygon), outlines, the triangle mesher and gmsh "
                    "(straight element edges on the chords, no curved elements), 3D prisms and tapers, fab layouts. "
                    "Optical resonators: the outline of a disk lies on average 3.3 / segments^2 of its radius inside "
                    "the curve (720: 6e-6), which raises the frequencies of its resonances by about that fraction, "
                    "and validation warns in resonance studies where the chords matter. The chords of a disk scatter "
                    "practically no light while segments is above 3 times the azimuthal order of the mode; below twice "
                    "that order they do. A shape with several radii at one angle needs a polygon or a "
                    "spline."),
    GeometryKind('point', 'Point', 'point', (
        _length('x', 2e-6, 'x', 'x of the point.',
                f'x of the point, {_TIP_FROM_ORIGIN}.'),
        _length('y', 2e-6, 'y', 'y of the point.',
                f'y of the point, {_TIP_FROM_ORIGIN}.'), _PLANE_Z),
        summary='A point, used to place point sources and probes.',
        description='Zero-area point entity for sources, probes and monitors (point source, field probe, '
                    'temperature probe).'),
    GeometryKind('line', 'Line segment', 'line', (
        _length('x0', 1e-6, 'Start x', 'x of the start point.',
                f'x of the start point, {_TIP_FROM_ORIGIN}.'),
        _length('y0', 2e-6, 'Start y', 'y of the start point.',
                f'y of the start point, {_TIP_FROM_ORIGIN}.'),
        _length('x1', 3e-6, 'End x', 'x of the end point; x1 = x0 makes a vertical line.',
                "x of the end point. Equal to 'Start x' gives a vertical line.\n\n"
                'Lines used by electromagnetic sources and monitors must be horizontal or vertical.'),
        _length('y1', 2e-6, 'End y', 'y of the end point; y1 = y0 makes a horizontal line.',
                "y of the end point. Equal to 'Start y' gives a horizontal line."), _PLANE_Z),
        summary='A straight segment, used to place line sources, beams and monitors.',
        description='Zero-area line segment for sources, probes and monitors (line source, gaussian beam, flux '
                    'monitor); lines used by EM features must be horizontal or vertical.'),
    GeometryKind('union', 'Union', 'domain', (_COMPOSITE_INPUTS,), composite=True,
                 summary='Combines objects: a cell is inside if it is inside any of them.',
                 description='Union of domain objects: a cell centre inside any input is inside. ' + _CONSUMES_INPUTS),
    GeometryKind('intersection', 'Intersection', 'domain', (_COMPOSITE_INPUTS,), composite=True,
                 summary='Overlap of objects: a cell is inside only where all of them overlap.',
                 description='Intersection of domain objects: a cell centre must be inside every input. '
                             + _CONSUMES_INPUTS),
    GeometryKind('difference', 'Difference', 'domain', (
        Param(name='base', kind='ref', default=None, label='Base object', ref_kind='geometry',
              help='Domain object the others are subtracted from; consumed.',
              tip='Object the others are cut out of.\n\n'
                  'It then belongs to this object: selections list it as a part of it.'),
        Param(name='subtract', kind='names', default=(), label='Objects to subtract', ref_kind='geometry',
              help='Domain objects removed from the base (may be empty); each is consumed.',
              tip="Objects cut out of 'Base object'; the list can be empty.\n\n"
                  'They then belong to this object: selections list them as parts of it.')),
        composite=True,
        summary='One object with other objects cut out of it.',
        description='The base object minus the subtracted objects: a cell centre inside the base and outside every '
                    'subtracted object is inside. ' + _CONSUMES_INPUTS),
    GeometryKind('array', 'Array', 'domain', (
        Param(name='base', kind='ref', default=None, label='Base object', ref_kind='geometry',
              help='Domain object repeated (a primitive or a composite); the first copy, at its own position; '
                   'consumed.',
              tip='Object repeated on the grid; it stays where it is as the first copy.\n\n'
                  'It then belongs to this array.'),
        Param(name='nx', kind='int', default=2, label='Copies along x', unit='1', min=1.0,
              help='Number of copies along x, the base included.',
              tip='How many copies along x, counting the base object.'),
        Param(name='ny', kind='int', default=2, label='Copies along y', unit='1', min=1.0,
              help='Number of copies along y, the base included.',
              tip='How many copies along y, counting the base object.'),
        Param(name='pitch_x', kind='float', default=1e-6, label='Pitch x', unit='m', min=0.0, min_exclusive=True,
              help='Displacement between neighbouring copies along x: copy (i, j) is the base moved by (i pitch_x, j '
                   'pitch_y). Copies whose bounding boxes overlap get a validation warning (they merge into one '
                   'region).',
              tip='Distance from one copy to the next along x.'),
        Param(name='pitch_y', kind='float', default=1e-6, label='Pitch y', unit='m', min=0.0, min_exclusive=True,
              help='Displacement between neighbouring copies along y.',
              tip='Distance from one copy to the next along y.'),
        Param(name='nz', kind='int', default=1, label='Copies along z', unit='1', min=1.0,
              help='Number of copies along z, the base included; above 1 it needs pitch_z. 3D models only (1 in 2D).',
              tip='How many copies along z, counting the base object. ' + _TIP_ONLY_3D),
        Param(name='pitch_z', kind='float', default=None, label='Pitch z', unit='m', optional=True, min=0.0,
              min_exclusive=True,
              help='Displacement between neighbouring copies along z; needed when nz > 1. A base with an open z end '
                   '(z0 / z1 null) reaches the domain top / bottom in every copy, so such copies overlap. '
                   + _ONLY_3D,
              tip='Distance from one copy to the next along z; needed when there is more than one copy along z. '
                  + _TIP_ONLY_3D)),
        composite=True,
        summary='Repeats one object on a rectangular grid of copies (holes of a photonic crystal, pillar arrays).',
        description='Rectangular array of nx x ny (x nz in 3D) copies of the base object, copy (i, j, k) moved by (i '
                    'pitch_x, j pitch_y, k pitch_z); a union of the copies, acting as one domain object (see the '
                    'array note). Meshes follow every copy (triangles: curved edges on circles, ellipses and '
                    'rounded-rectangle arcs; gmsh tetrahedra: the solids of each copy). Composite bases are copied '
                    'whole (a hole with a ring cut out, nested arrays). At most ' + f'{ARRAY_MAX_COPIES}' + ' copies. '
                    + _CONSUMES_INPUTS),
    GeometryKind(VARIED_KIND, 'Array of varying copies', 'domain', (
        Param(name='base', kind='ref', default=None, label='Base object', ref_kind='geometry',
              help='Domain object repeated (a primitive or a composite), consumed. Its settings, and those of every '
                   'object it is made of, may use the copy indices i, j, k and the names of define besides parameters.',
              tip='Object repeated in a row or on a grid.\n\n'
                  'Its sizes can be formulas of i, j and k, the numbers of the copy along x, y and z: a radius of '
                  'r0 + 5e-9*i grows by 5 nm from copy to copy. It then belongs to this array.'),
        Param(name='nx', kind='int', default=5, label='Copies along x', unit='1', min=1.0,
              help='Number of copies along x (parameters only, no copy index).',
              tip='How many copies along x, counting those left out.'),
        Param(name='ny', kind='int', default=1, label='Copies along y', unit='1', min=1.0,
              help='Number of copies along y (parameters only, no copy index).',
              tip='How many copies along y, counting those left out.'),
        Param(name='pitch_x', kind='float', default=0.0, label='Pitch x', unit='m', min=0.0,
              help='Length along x of the cell of copy (i, j, k), an expression of i, j, k, the names of define and '
                   'parameters. The cells lie side by side and the base is drawn at the middle of its cell, so '
                   'neighbours are (pitch_x(i) + pitch_x(i + 1)) / 2 apart (a constant: the pitch of array). 0 = not '
                   "moved: the base places itself, e.g. cx = 'R*cos(2*pi*i/n)'.",
              tip='Length of the cell a copy stands in the middle of. The cells are put side by side.\n\n'
                  'With one number all copies are this far apart. As a formula of i, such as a0 + 2e-9*i, the '
                  'distance between two neighbours is the mean of their two values.\n\n'
                  '0 leaves the copies where the formulas of the base put them.'),
        Param(name='pitch_y', kind='float', default=0.0, label='Pitch y', unit='m', min=0.0,
              help='Length along y of the cell of copy (i, j, k), as pitch_x.',
              tip='The same along y.'),
        Param(name='count_from', kind='choice', default='first', label='Count from', choices=('first', 'centre'),
              choice_labels=(('first', 'The first copy (0, 1, 2, ...)'), ('centre', 'The centre (..., -1, 0, 1, ...)')),
              help="Where i, j and k are 0. 'first': 0, 1, 2, ... with the base as drawn (moved by no pitch) at i = j = "
                   "k = 0. 'centre': from -(n - 1)/2 to (n - 1)/2 in steps of 1 (halves for even n) with the base as "
                   'drawn in the middle of the array: expressions of abs(i) or i**2 then give a mirror-symmetric row.',
              tip='- The first copy: i is 0 for the first copy and grows from there; the base object is drawn at the '
                  'first copy.\n'
                  '- The centre: i is 0 in the middle and negative on the left, so a formula of abs(i) gives a '
                  'symmetric row; the base object is drawn in the middle. An even number of copies has the values '
                  '-0.5 and 0.5 next to the middle.'),
        Param(name='define', kind='definitions', default='', label='Definitions', variables=COPY_INDICES,
              help="Names for expressions of the copy, 'name = expression' separated by ';', each using i, j, k, "
                   'parameters and the names before it. The base, pitch_x / y / z and leave_out may use them. E.g. '
                   "'u = min(abs(i)/8, 1); s = 3*u**2 - 2*u**3' with a radius 'r0 + (r1 - r0)*s'.",
              tip='Names for formulas that several settings of the copies share, separated by semicolons.\n\n'
                  'Example: s = min(i/8, 1) grows from 0 to 1 over the first 8 copies. The base object and the '
                  'pitches can then use s.'),
        Param(name='leave_out', kind='float', default=0.0, label='Leave out if', unit='1',
              help="Copies for which this expression of i, j, k is not 0 are not made; their cells stay empty. "
                   "'(j == 0)*(abs(i) <= 1)' leaves out three in a row, 'i == 4' one.",
              tip='Condition for missing copies: a copy is left out where it is true.\n\n'
                  'Example: (j == 0)*(abs(i) <= 1) leaves out three neighbours of one row. 0 keeps all copies.'),
        Param(name='nz', kind='int', default=1, label='Copies along z', unit='1', min=1.0,
              help='Number of copies along z. 3D models only (1 in 2D).',
              tip='How many copies along z. ' + _TIP_ONLY_3D),
        Param(name='pitch_z', kind='float', default=None, label='Pitch z', unit='m', optional=True, min=0.0,
              help='Length along z of the cell of copy (i, j, k), as pitch_x; needed when nz > 1. ' + _ONLY_3D,
              tip='The same along z; needed when there is more than one copy along z. ' + _TIP_ONLY_3D)),
        composite=True,
        summary='Repeats one object with sizes and distances that change from copy to copy (tapered cavities, chirped '
                'gratings, rings of holes).',
        description='Copies of the base object whose settings are expressions of the copy index: i along x, j along y, '
                    'k along z. The base is drawn once and evaluated for every copy, so all its dimensions can vary, '
                    'also where it is a composite. Each copy becomes an ordinary shape and the array a union of them: '
                    'meshes, masks and exports are those of the same shapes drawn one by one (see the array note). '
                    f'At most {VARIED_MAX_COPIES} copies. No model parameter may be called i, j or k; no array of '
                    'varying copies inside another one. Identical copies: use array. ' + _CONSUMES_INPUTS),
    GeometryKind(PRINTED_KIND, 'Printed shape (lithography)', 'domain', (
        Param(name='inputs', kind='names', default=(), label='Mask shapes', ref_kind='geometry',
              help='Domain objects drawn on the mask (at least one; their union is the opening / line pattern); each '
                   'is consumed. 3D: upright shapes with vertical walls that share z0 and z1, which the result keeps.',
              tip='The shapes as drawn on the mask.\n\nThey then belong to this object only; the simulation sees the '
                  'printed shape instead of them.'),
        _length('blur', 5e-8, 'Blur length',
                'Standard deviation of the Gaussian blur of the mask image; right-angled corners retreat by 0.77 blur '
                'along their diagonal, details below about 2 blur shrink or vanish.',
                'How strongly the exposure smears the drawing: corners become round over about this length, and '
                'details smaller than about twice this length shrink or disappear.\n\nTake it from test structures of '
                'your process.', positive=True),
        Param(name='threshold', kind='float', default=0.5, label='Print threshold', unit='1', min=0.0, max=1.0,
              min_exclusive=True,
              help='Image value (mask blurred, 1 = deep inside, 0 = far outside) from which the shape prints. 0.5 '
                   'keeps straight edges of wide shapes in place; another value moves them outward by -blur '
                   'ndtri(threshold) (0.4: +0.253 blur, 0.6: -0.253 blur).',
              tip='How much exposure it takes to print, between 0 and 1.\n\n0.5 keeps long straight edges where they '
                  'were drawn. Lower values make every shape larger, higher values smaller.'),
        _length('bias', 0.0, 'Etch offset',
                'Every edge moves outward by this length after printing (negative: inward), corners mitred.',
                'Distance every edge moves outward after printing, for example during the etch; negative makes the '
                'shape smaller.'),
        Param(name='tolerance', kind='float', default=None, label='Outline tolerance', unit='m', optional=True, min=0.0,
              min_exclusive=True,
              help='Largest distance between the printed outline and its straight chords (at most blur / 4); null = '
                   'blur / 50. Every chord end is a mesh vertex: a larger value gives fewer elements at the corners.',
              tip='How closely straight pieces follow the rounded outline. Leave empty for a fiftieth of the blur '
                  'length.\n\nA larger value puts fewer mesh points on the corners.')),
        composite=True,
        summary='The shape a mask really prints: rounded corners, shortened line ends and an etch offset.',
        description='What lithography makes of the input shapes: the outline where their union, blurred by a 2D '
                    'Gaussian (standard deviation blur), reaches threshold, moved outward by bias; polygons again (see '
                    'the note on printed shapes). ' + _CONSUMES_INPUTS),
    GeometryKind('box', 'Box', 'domain', (
        _length('x0', 1.5e-6, 'Corner 1, x', 'x of one corner (corners in any order).',
                f'x of one corner, {_TIP_FROM_ORIGIN}.'),
        _length('y0', 1.5e-6, 'Corner 1, y', 'y of the same corner as x0.', "y of the same corner as 'Corner 1, x'."),
        _length('z0', 1.5e-6, 'Corner 1, z', 'z of the same corner as x0.', "z of the same corner as 'Corner 1, x'."),
        _length('x1', 2.5e-6, 'Corner 2, x', 'x of the opposite corner.', 'x of the opposite corner.'),
        _length('y1', 2.5e-6, 'Corner 2, y', 'y of the opposite corner.', 'y of the opposite corner.'),
        _length('z1', 2.5e-6, 'Corner 2, z', 'z of the opposite corner.', 'z of the opposite corner.')),
        dimensions=(3,),
        summary='Box aligned with the x, y and z axes, given by two opposite corners (3D models).',
        description='Axis-aligned box (3D domain object) between two opposite corners, half-open on every axis; the '
                    'same as a rectangle with z0 / z1. 3D models only.'),
    GeometryKind('cylinder_z', 'Cylinder (z axis)', 'domain', (
        _length('cx', 2e-6, 'Centre x', 'x of the axis.', _TIP_CENTRE_X),
        _length('cy', 2e-6, 'Centre y', 'y of the axis.', _TIP_CENTRE_Y),
        _length('r', 0.5e-6, 'Radius', 'Radius (closed test).', 'Radius, greater than 0.',
                positive=True),
        _length('z0', 1.5e-6, 'Bottom z', 'One end along z (ends in any order; half-open in z).',
                'Height of one end.'),
        _length('z1', 2.5e-6, 'Top z', 'The other end along z.', 'Height of the other end.')),
        dimensions=(3,),
        summary='Cylinder standing along z, given by its axis position, radius and end heights (3D models).',
        description='Cylinder with its axis along z (3D domain object): a circle extruded from z0 to z1 (a circle '
                    "with axis 'x' / 'y' gives a cylinder along x / y, sidewall_angle a cone). 3D models only."),
    GeometryKind('sphere', 'Sphere', 'domain', (
        _length('cx', 2e-6, 'Centre x', 'x of the centre.', _TIP_CENTRE_X),
        _length('cy', 2e-6, 'Centre y', 'y of the centre.', _TIP_CENTRE_Y),
        _length('cz', 2e-6, 'Centre z', 'z of the centre.', _TIP_CENTRE_Z),
        _length('r', 0.5e-6, 'Radius', 'Radius (closed test).',
                'Radius of the sphere, greater than 0.', positive=True)),
        dimensions=(3,),
        summary='Sphere given by its centre and radius (3D models).',
        description='Sphere (3D domain object) of radius r around (cx, cy, cz), closed; the 2D canvas draws its '
                    'cross-section at the shown layer. 3D models only.'),
    GeometryKind('cad_solid', 'CAD solid (STEP / IGES / BREP)', 'domain', (
        Param(name='file', kind='str', default='part.step', label='CAD file',
              help='Path of a STEP (.step / .stp), IGES (.iges / .igs) or BREP (.brep / .brp) file holding solids, '
                   'relative to the model file (absolute allowed); ASCII, no double quotes. gmsh reads it (its '
                   "OpenCASCADE importer), so the model needs the gmsh program and every mesh 'tetrahedra' with "
                   "mesher 'gmsh'.",
              tip='The CAD file to import, next to the model file or given by its full path.\n\n'
                  'It must hold solid bodies (not only surfaces). Needs the gmsh program and a tetrahedron mesh made '
                  'by gmsh.'),
        Param(name='scale', kind='float', default=1e-3, label='Scale', unit='m', min=0.0, min_exclusive=True,
              help='Metres per file unit: model point = scale x file point + (x, y, z). gmsh reads STEP / IGES '
                   'coordinates in millimetres (1e-3, the default) and BREP as stored.',
              tip='Length of one file unit in metres: 0.001 for millimetres (the usual STEP unit), 1e-6 for '
                  'micrometres.'),
        _length('x', 0.0, 'Offset x', 'Translation along x added after the scaling.',
                'Distance the imported shape is moved along x after scaling.'),
        _length('y', 0.0, 'Offset y', 'Translation along y added after the scaling.',
                'Distance the imported shape is moved along y after scaling.'),
        _length('z', 0.0, 'Offset z', 'Translation along z added after the scaling.',
                'Distance the imported shape is moved along z after scaling.'),
        Param(name='volume', kind='int', default=0, label='Volume number', unit='1', min=0.0,
              help='Which solid of the file this object is: 1-based in gmsh import order, 0 = every solid of the file '
                   'as one object. Give one cad_solid per solid (same file, scale and offset) to paint them with '
                   'different materials; the file is imported once.',
              tip='Which solid body of the file this object stands for, counting from 1 in the order gmsh reads '
                  'them; 0 takes all of them as one object.\n\nAdd one CAD solid per body (same file) to give the '
                  'bodies different materials.')),
        dimensions=(3,),
        summary='Solid bodies imported from a STEP, IGES or BREP CAD file (3D models, tetrahedron meshes made by '
                'Gmsh).',
        description='Imported CAD solid (3D domain object): the solid(s) of a STEP / IGES / BREP file, scaled and '
                    'moved, fragmented into the gmsh tetrahedron mesh so its surfaces are element faces; elements '
                    'belong to it by the mesher (each gmsh fragment inside the solid), not by a point test. Previews, '
                    'estimates and the 2D canvas use its bounding box from gmsh. Not a composite input. 3D models with '
                    "every mesh 'tetrahedra' and mesher 'gmsh' only."),
    GeometryKind('sheet', 'Sheet (zero thickness)', 'sheet', (
        Param(name='normal', kind='choice', default='z', label='Normal axis', choices=('z', 'x', 'y'),
              choice_labels=(('z', 'z (sheet in an x-y plane)'), ('x', 'x (sheet in a y-z plane)'),
                             ('y', 'y (sheet in an x-z plane)')),
              help="Axis normal to the sheet's plane; the shape's (x, y) are read as (x, y) / (y, z) / (x, z) for "
                   "normal 'z' / 'x' / 'y' (as a prism's extrusion axis).",
              tip='Direction the sheet faces.\n\n- z: a horizontal sheet, drawn with x and y\n- x or y: a '
                  "vertical sheet; its x and y are read as y, z (normal x) or x, z (normal y)."),
        _length('position', 2e-6, 'Plane position', "Coordinate of the sheet's plane along the normal axis.",
                f'Where the sheet lies along its normal axis, {_TIP_FROM_ORIGIN}.'),
        Param(name='shape', kind='choice', default='rectangle', label='Shape', choices=('rectangle', 'polygon'),
              help='Outline in the plane: a rectangle (x0, y0, x1, y1) or a simple polygon (points).',
              tip='A rectangle given by two corners or a polygon given by its corner points.'),
        _length('x0', 1.5e-6, 'Corner 1, x', "First in-plane coordinate of one corner (shape 'rectangle').",
                "One corner's first in-plane coordinate (x for a horizontal sheet).", visible_if=_SHEET_RECTANGLE),
        _length('y0', 1.5e-6, 'Corner 1, y', "Second in-plane coordinate of that corner (shape 'rectangle').",
                "The same corner's second in-plane coordinate (y for a horizontal sheet).",
                visible_if=_SHEET_RECTANGLE),
        _length('x1', 2.5e-6, 'Corner 2, x', 'First in-plane coordinate of the opposite corner.',
                "The opposite corner's first in-plane coordinate.", visible_if=_SHEET_RECTANGLE),
        _length('y1', 2.5e-6, 'Corner 2, y', 'Second in-plane coordinate of the opposite corner.',
                "The opposite corner's second in-plane coordinate.", visible_if=_SHEET_RECTANGLE),
        Param(name='points', kind='points', default=((1.5e-6, 1.5e-6), (2.5e-6, 1.5e-6), (2e-6, 2.5e-6)),
              label='Vertices', unit='m', visible_if=(('shape', ('polygon',)),),
              help="Vertices [(x, y), ...] in the plane axes (shape 'polygon'): at least 3, a simple polygon (no "
                   'crossing edges); implicitly closed.',
              tip='Corner points as in-plane x, y pairs separated by semicolons: at least 3, edges must not '
                  'cross.'),
        Param(name='sheet_kind', kind='choice', default=SHEET_KINDS[0], label='Sheet type', choices=SHEET_KINDS,
              choice_labels=((PEC_SHEET, 'Perfect conductor'), (RESISTIVE_SHEET, 'Resistive / impedance sheet'),
                             (LUMPED_PORT_SHEET, 'Lumped port')),
              help="What the sheet is: 'pec' = a perfect electric conductor of zero thickness (em_fdfd_3d on "
                   "tetrahedra fixes the tangential E on it); 'resistive' = a thin resistive / impedance film whose "
                   "sheet impedance a sheet_impedance feature of em_fdfd_3d sets; 'lumped_port' = the gap a "
                   'lumped_port feature of em_fdfd_3d drives (a rectangle). Other physics see plain interior faces.',
              tip='Perfect conductor: an infinitely thin metal sheet. Resistive: a thin film with a sheet resistance '
                  '(set by a Sheet impedance feature). Lumped port: the rectangle a Lumped port feature drives '
                  'between two conductors.')),
        dimensions=(3,),
        summary='Zero-thickness planar sheet: a thin metal plate, a resistive film or a lumped port gap (3D models, '
                'tetrahedron meshes).',
        description='Zero-thickness planar sheet (sheet object, not a domain object: no material, no selection) in a '
                    'plane normal to x, y or z: a rectangle or simple polygon embedded in the tetrahedron mesh so '
                    'element faces cover it (TetrahedronMesh.sheets; gmsh fragments it, the builtin Kuhn split makes '
                    'its plane and vertex lines node planes, so there its edges must run along the axes); sheet_kind '
                    'pec is a perfect conductor for em_fdfd_3d on tetrahedra, resistive takes the impedance of a '
                    'sheet_impedance feature, lumped_port is the gap of a lumped_port feature. A mesh refinement of a '
                    'sheet (inside / surface) sizes the elements on the rectangle bounding it in its plane. 3D models '
                    "with every mesh 'tetrahedra' (no sweep_axis) only."),
)}
_ARC_STEP = 2.0 * math.acos(1.0 - _ARC_SAGITTA)   # rad per chord
PRISM_KINDS = ('rectangle', 'rounded_rectangle', 'circle', 'ellipse', *POLYGON_KINDS)   # 2D kinds in 3D
CAD_KIND = 'cad_solid'   # imported CAD solid: a box of its gmsh bounds for previews, membership from the mesh
SHEET_KIND = 'sheet'     # zero-thickness planar sheet (entity kind 'sheet')
_BOX_LIKE_KINDS = ('rectangle', 'box', CAD_KIND)   # xy tests on (x0, y0, x1, y1) (a CAD solid: its bounding box)
_QUARTER_TURN_STARTS = (-0.5 * math.pi, 0.0, 0.5 * math.pi, math.pi)   # corner arcs, counter-clockwise from (x1, y0)


def rounded_corners(values) -> tuple:
    """((cx, cy, t_start), ...) of a rounded_rectangle's four quarter-circle corners (sorted corners, radius r, arc
    t_start .. t_start + pi / 2), counter-clockwise from the (x1, y0) corner."""
    x0, y0, x1, y1, radius = values['x0'], values['y0'], values['x1'], values['y1'], values['r']
    centres = ((x1 - radius, y0 + radius), (x1 - radius, y1 - radius), (x0 + radius, y1 - radius),
               (x0 + radius, y0 + radius))
    return tuple((cx, cy, start) for (cx, cy), start in zip(centres, _QUARTER_TURN_STARTS))


def _rounded_outline_points(values, n_per_arc) -> np.ndarray:
    """Float64 (4 (n_per_arc + 1), 2) open outline of a rounded_rectangle, counter-clockwise: every corner arc sampled
    at n_per_arc + 1 points (r = 0: repeated corner points), so the count never depends on r."""
    angles = np.linspace(0.0, 0.5 * math.pi, int(n_per_arc) + 1)
    radius = values['r']
    return np.concatenate([np.column_stack([cx + radius * np.cos(start + angles), cy + radius * np.sin(start + angles)])
                           for cx, cy, start in rounded_corners(values)])


def polygon_corners(values) -> list:
    """The vertices of a polygon as drawn: of one with rounded corners not its sampled outline values['points']."""
    return values.get('corner_points') or values['points']


def rounded_polygon_pieces(values) -> list:
    """[((x, y) start, arc), ...] of the outline of a resolved polygon with rounded corners in the order of its corners:
    each piece runs to the start of the next one, a line (arc None) or arc = ((cx, cy), radius, start angle, turning
    angle [rad], < 0: clockwise). Every user of the outline goes through here: the sampled values['points'] of masks and
    layouts, the curves of the triangle mesher, the arcs of gmsh. [] for a polygon with sharp corners."""
    if not values.get('corner_points'):
        return []
    corners, radii = np.asarray(values['corner_points'], dtype=np.float64), np.asarray(values['corner_radii'])
    incoming, outgoing, lengths, turning, reach = _corner_geometry(corners, radii)
    pieces = []
    flat = np.roll(lengths, 1) - np.roll(reach, 1) - reach    # of the edge before each corner
    limit = _RADIUS_SLACK * float(lengths.max())
    for index, corner in enumerate(corners):
        following = (index + 1) % len(corners)
        if reach[index] > 0.0:
            side = math.copysign(1.0, turning[index])
            start = corner - reach[index] * incoming[index]
            inward = side * np.array([-incoming[index][1], incoming[index][0]])
            pieces.append((tuple(start.tolist()), (tuple((start + radii[index] * inward).tolist()), float(radii[index]),
                                                   math.atan2(-inward[1], -inward[0]), float(turning[index]))))
            corner = corner + reach[index] * outgoing[index]
        if flat[following] > limit:   # arcs that meet have no line between them
            pieces.append((tuple(corner.tolist()), None))
    return pieces


def _corner_geometry(corners, radii) -> tuple:
    """(unit vectors of the edge into and out of each corner (n, 2), length of the edge after it [m], turning angle
    [rad], > 0 to the left, length [m] its arc takes of both edges) of a closed polygon."""
    edges = np.roll(corners, -1, axis=0) - corners
    lengths = np.hypot(*edges.T)
    if np.any(lengths <= 1e-9 * lengths.max()):
        raise ValueError(f'polygon vertex {int(np.argmin(lengths)) + 1} repeats the next one; remove it')
    outgoing = edges / lengths[:, None]
    incoming = np.roll(outgoing, 1, axis=0)
    turning = np.arctan2(incoming[:, 0] * outgoing[:, 1] - incoming[:, 1] * outgoing[:, 0],
                         np.sum(incoming * outgoing, axis=1))
    reach = np.where(np.abs(turning) > _FLAT_CORNER, radii * np.tan(0.5 * np.abs(turning)), 0.0)
    return incoming, outgoing, lengths, turning, reach


def _sampled_pieces(pieces, step) -> list:
    """[(x, y), ...] of rounded_polygon_pieces with chords of at most `step` [rad] on the arcs; the count follows from
    the turning angles alone."""
    points = []
    for index, (start, arc) in enumerate(pieces):
        points.append(start)
        if arc is not None:
            centre, radius, angle, turning = arc
            count = max(2, math.ceil(abs(turning) / step - 1e-6))
            angles = angle + turning * np.arange(1, count) / count
            points += zip((centre[0] + radius * np.cos(angles)).tolist(), (centre[1] + radius * np.sin(angles)).tolist())
    return points


@dataclass(frozen=True)
class ResolvedShape:
    name: str
    kind: str
    values: dict              # evaluated floats; rectangle corners sorted (x0 <= x1, y0 <= y1); prism 'axis' text


def _axis(values) -> str:
    """Extrusion axis of a prism's values ('z' when absent: internal plain shapes carry none)."""
    return values.get('axis') or 'z'


def is_plain(shape) -> bool:
    """True unless shape is a prism extruded along x / y or with tilted side walls: a plain object's xy cross-section
    is its 2D shape wherever its z interval holds it."""
    values = shape.values
    return shape.kind not in PRISM_KINDS or (_axis(values) == 'z' and not values.get('sidewall_angle'))


# ---- entity listings ----
def composite_inputs(kind, values) -> list:
    """Object names a composite reads ('names' and 'ref' params, defaults when absent), in order; a resolved array
    (values from resolve_geometry): its copies, the base first."""
    if kind.name == 'array' and isinstance(values.get('inputs'), list):
        return list(values['inputs'])
    inputs = []
    for param in kind.params:
        value = values.get(param.name, param.default)
        if param.kind == 'names' and isinstance(value, (list, tuple)):
            inputs.extend(item for item in value if isinstance(item, str) and item)
        elif param.kind == 'ref' and isinstance(value, str) and value:
            inputs.append(value)
    return inputs


def primitive_names(name, shapes) -> list:
    """Names of the plain shapes under resolved object name: itself, or its composite inputs recursively (inputs
    missing from shapes skipped)."""
    kind = GEOMETRY_KINDS[shapes[name].kind]
    if not kind.composite:
        return [name]
    return [primitive for item in composite_inputs(kind, shapes[name].values) if item in shapes
            for primitive in primitive_names(item, shapes)]


def consumed_objects(spec) -> set:
    """Names used as inputs of composite objects (selectable as parts of them only: object_parts)."""
    consumed = set()
    for obj in spec.geometry:
        kind = GEOMETRY_KINDS.get(obj.kind)
        if kind is not None and kind.composite and isinstance(obj.params, dict):
            consumed.update(composite_inputs(kind, obj.params))
    return consumed


def object_parts(spec) -> dict:
    """{'<composite>.<part>': (composite, ..., part)}: every object under a composite that is no input itself, at any
    depth, with the chain of objects down to it (spec order). The name stands for the part's region as drawn: also where
    the composite cuts it away (the hole of a difference), and in every copy of an array on the way. Shapes on a mask
    (under a printed object) are no parts of the device."""
    objects = {obj.name: obj for obj in spec.geometry}
    consumed, masks = consumed_objects(spec), mask_objects(spec)
    parts = {}

    pending = [(obj.name,) for obj in reversed(spec.geometry) if obj.name not in consumed]
    while pending:   # depth first
        chain = pending.pop()
        if len(chain) > 1:
            parts[f'{chain[0]}{PART_SEPARATOR}{chain[-1]}'] = chain
        obj = objects[chain[-1]]
        kind = GEOMETRY_KINDS.get(obj.kind)
        if kind is None or not kind.composite or not isinstance(obj.params, dict):
            continue
        pending.extend((*chain, name) for name in reversed(list(composite_inputs(kind, obj.params)))
                       if name in objects and name not in masks and name not in chain)   # a cycle: resolve_geometry
    return parts


def drawn_object(entity) -> str:
    """Name of the geometry object of the spec that an entity stands for: '<composite>.<part>' -> the part."""
    return entity.rpartition(PART_SEPARATOR)[2]


def selected_parts(spec, names=None) -> dict:
    """The object_parts among `names` (None: what the entity lists and mesh sizes of the spec name)."""
    named = [name for name in (spec.entity_names() if names is None else names) if PART_SEPARATOR in name]
    if not named:
        return {}
    parts = object_parts(spec)
    return {name: parts[name] for name in dict.fromkeys(named) if name in parts}


def varied_members(spec) -> dict:
    """{object under an array of varying copies, at any depth: that array}: their settings take the copy indices."""
    objects = {obj.name: obj for obj in spec.geometry}
    members = {}
    for obj in spec.geometry:
        pending = [obj.name] if obj.kind == VARIED_KIND else []
        while pending:
            inner = objects[pending.pop()]
            kind = GEOMETRY_KINDS.get(inner.kind)
            if kind is None or not kind.composite or not isinstance(inner.params, dict):
                continue
            for name in composite_inputs(kind, inner.params):
                if name in objects and name not in members and name != obj.name:
                    members[name] = obj.name
                    pending.append(name)
    return members


def value_parameters(spec, name, parameters) -> dict:
    """The parameters to check the settings of geometry object `name` with: under (or of) an array of varying copies
    also i, j, k and the names it defines, at its first copy (what does not evaluate is left out: resolve_geometry
    reports it)."""
    obj = next((obj for obj in spec.geometry if obj.name == name), None)
    if obj is not None and obj.kind != VARIED_KIND:
        owner = varied_members(spec).get(name)
        obj = None if owner is None else next(obj for obj in spec.geometry if obj.name == owner)
    if obj is None or not isinstance(obj.params, dict):
        return parameters
    try:
        first = [axis[0] for axis in _copy_indices(_varied_counts(obj.params, parameters),
                                                   obj.params.get('count_from') == 'centre')]
        return _copy_namespace(parameters, first, definition_texts(obj.params.get('define', '')))
    except (ValueError, TypeError):
        return {**parameters, **dict.fromkeys(COPY_INDICES, 0.0)}


def mask_objects(spec) -> set:
    """Names of the objects a printed object is made from, at any depth: drawings on a mask, no part of the device."""
    objects = {obj.name: obj for obj in spec.geometry}
    pending = [item for obj in spec.geometry if obj.kind == PRINTED_KIND and isinstance(obj.params, dict)
               for item in composite_inputs(GEOMETRY_KINDS[PRINTED_KIND], obj.params)]
    found = set()
    while pending:
        name = pending.pop()
        obj = objects.get(name)
        if obj is None or name in found:
            continue
        found.add(name)
        kind = GEOMETRY_KINDS.get(obj.kind)
        if kind is not None and kind.composite and isinstance(obj.params, dict):
            pending += composite_inputs(kind, obj.params)
    return found


def _objects_of_kind(spec, wanted_entity_kind, exclude=frozenset()) -> list:
    return [obj.name for obj in spec.geometry
            if obj.kind in GEOMETRY_KINDS and GEOMETRY_KINDS[obj.kind].entity_kind == wanted_entity_kind
            and obj.name not in exclude]


def domain_entities(spec) -> list:
    return ['all'] + _objects_of_kind(spec, 'domain', consumed_objects(spec))


def tagged_objects(spec, shapes) -> list:
    """Resolved domain objects whose elements and faces a mesh tags: those of domain_entities, then the selected parts."""
    return ([name for name in domain_entities(spec) if name != 'all' and name in shapes]
            + [name for name in shapes if PART_SEPARATOR in name])


def boundary_entities(spec) -> list:
    return list(outer_faces(spec)) + _objects_of_kind(spec, 'domain', consumed_objects(spec))


def interface_entities(spec) -> list:
    """Domain objects whose outline an 'interface' selection may hold (no 'all', no outer faces)."""
    return _objects_of_kind(spec, 'domain', consumed_objects(spec))


def point_entities(spec) -> list:
    return _objects_of_kind(spec, 'point')


def line_entities(spec) -> list:
    return _objects_of_kind(spec, 'line')


def expand_entities(spec, entities) -> list:
    """Replace named selections by their entities (recursively, dedup, order kept); ValueError on a cycle."""
    selections = {selection.name: selection for selection in spec.selections}
    expanded = {}   # name -> None, in order
    pending = [(name, ()) for name in reversed(list(entities))]   # depth first; no recursive closure (a cycle per call)
    while pending:
        name, path = pending.pop()
        if not isinstance(name, str):
            raise ValueError(f'entity names must be text, got {name!r}')
        selection = selections.get(name)
        if selection is None:
            expanded[name] = None
            continue
        if name in path:
            raise ValueError('selection cycle: ' + ' -> '.join([*path[path.index(name):], name]))
        pending.extend((child, (*path, name)) for child in reversed(list(selection.entities)))
    return list(expanded)


def material_selections(spec, failed=None) -> list:
    """expand_entities of each spec material's selection, in order; `failed` for one that fails to expand (validate
    reports it)."""
    selections = []
    for material in spec.materials:
        try:
            selections.append(expand_entities(spec, material.selection))
        except (ValueError, TypeError):
            selections.append(failed)
    return selections


def line_orientation(values, size_x, size_y):
    """'horizontal' | 'vertical' when the segment is axis-aligned within AXIS_TOLERANCE, else None."""
    tolerance = AXIS_TOLERANCE * max(float(size_x), float(size_y))
    span_x = abs(values['x1'] - values['x0'])
    span_y = abs(values['y1'] - values['y0'])
    if span_y <= tolerance < span_x:
        return 'horizontal'
    if span_x <= tolerance < span_y:
        return 'vertical'
    return None


# ---- evaluation ----
def domain_size(spec, parameters) -> tuple:
    """Evaluated (size_x, size_y) [m] of the physical domain (a 1D model: size_y = LINE_SPANS of its coordinates, the
    logical span of its one cell across); ValueError (ExpressionError included) unless both > 0."""
    size_x = evaluate_scalar(spec.domain.size_x, parameters)
    if spec.domain.size_y is None:
        if spec.domain.coordinates not in LINE_SPANS:
            raise ValueError(f"domain coordinates must be one of {', '.join(LINE_SPANS)}, got "
                             f'{short_repr(spec.domain.coordinates)}')
        size_y = LINE_SPANS[spec.domain.coordinates]
    else:
        size_y = evaluate_scalar(spec.domain.size_y, parameters)
    if not (size_x > 0 and size_y > 0):
        raise ValueError(f'domain size must be > 0, got ({size_x:g}, {size_y:g}) m')
    return size_x, size_y


def domain_size_z(spec, parameters):
    """Evaluated size_z [m] of a 3D model (> 0, else ValueError), None for a 2D model (DomainSpec.size_z None)."""
    if spec.domain.size_z is None:
        return None
    size_z = evaluate_scalar(spec.domain.size_z, parameters)
    if not size_z > 0:
        raise ValueError(f'domain size_z must be > 0 (or null for a 2D model), got {size_z:g} m')
    return size_z


# ---- domain coordinates ----
DOMAIN_COORDINATES = ('cartesian', 'polar', 'spherical')
# 1D models (DomainSpec.size_y null, symmetry 2.20): logical y span of the one cell across ([m] Cartesian: totals per
# m^2; [rad] the full circle of a cylinder per m of length, theta 0..pi of a whole sphere)
LINE_SPANS = {'cartesian': 1.0, 'polar': 2.0 * math.pi, 'spherical': math.pi}
LINE_LABELS = {'cartesian': '1D slab (x)', 'polar': '1D cylindrical (r)', 'spherical': '1D spherical (r)'}
_QUARTER_TURN = 0.5 * math.pi


@dataclass(frozen=True)
class DomainMap:
    """In-plane grid of a 2D model or of a 3D model's xy plane (DomainSpec.coordinates; 3D polar = a cylindrical
    (r, phi, z) sector, z unmapped): 'cartesian', or a polar window drawn at its mapped
    position ('polar': x = r cos phi, y = r sin phi; 'spherical': the meridional half plane, x = r sin theta the
    distance to the rotation axis y, y = r cos theta). size_x / size_y = logical window sizes ([m]; [rad] on an angle);
    angle_wrap (polar): core.metric.ANGLE_WRAPS, y_hi joined to y_lo (no outer faces there). line (1D model): one cell
    across (size_y = LINE_SPANS), drawn on the x axis of the drawing plane: x = radius_min + the logical x (r, or the
    slab coordinate), y = 0; mapped on every kind."""
    kind: str
    size_x: float
    size_y: float
    radius_min: float = 0.0
    angle_min: float = 0.0
    angle_wrap: str = 'none'
    line: bool = False

    @property
    def mapped(self) -> bool:
        return self.kind != 'cartesian' or self.line

    @property
    def grid_text(self) -> str:
        """'1D slab (x)' ... of a line, else the coordinates kind (messages)."""
        return LINE_LABELS[self.kind] if self.line else self.kind

    @property
    def axisymmetric(self) -> bool:
        """True for 'spherical': every physics solves the window as rings about the y axis."""
        return self.kind == 'spherical'

    @property
    def radius_max(self) -> float:
        return self.radius_min + self.size_x

    @property
    def angle_max(self) -> float:
        return self.angle_min + self.size_y

    def coordinates(self) -> Coordinates:
        """core.metric.Coordinates of the Domain ('polar' for both polar kinds; line set on a 1D model)."""
        if self.kind == 'cartesian':
            return Coordinates(line=True) if self.line else CARTESIAN
        return Coordinates('polar', self.radius_min, self.angle_min, self.angle_wrap, line=self.line)

    def wrapped_faces(self) -> tuple:
        """('y_lo', 'y_hi') when a phi wrap joins them (no boundary there: features may not select them), else ()."""
        return ('y_lo', 'y_hi') if self.angle_wrap != 'none' else ()

    def to_physical(self, x_logical, y_logical, xp=np):
        """Drawing-plane (x, y) [m] of logical window positions (identity on a Cartesian grid; a line: (radius_min +
        x, 0), broadcast over both inputs)."""
        if self.line:
            return self.radius_min + x_logical + 0.0 * y_logical, 0.0 * (x_logical + y_logical)
        if not self.mapped:
            return x_logical, y_logical
        return to_cartesian(self.coordinates(), self.axisymmetric, x_logical, y_logical, xp)

    def to_logical(self, x, y):
        """Logical window (x, y) (r - radius_min, angle - angle_min on a mapped grid; a line: x - radius_min and the
        centre of its one cell) of drawing points (numpy)."""
        if self.line:
            x, _ = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
            return x - self.radius_min, np.full(x.shape, 0.5 * self.size_y)
        if not self.mapped:
            return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        return from_cartesian(self.coordinates(), self.axisymmetric, self.size_y, x, y)

    def contains(self, x, y, tolerance=0.0):
        """Bool (numpy, shape of x) of drawing points inside the closed window, within tolerance [m] (a line: on the
        x axis, |y| <= tolerance)."""
        if self.line:
            x_logical = np.asarray(x, dtype=np.float64) - self.radius_min
            return ((x_logical >= -tolerance) & (x_logical <= self.size_x + tolerance)
                    & (np.abs(np.asarray(y, dtype=np.float64)) <= tolerance))
        x_logical, y_logical = self.to_logical(x, y)
        angle_tolerance = (tolerance / np.maximum(x_logical + self.radius_min, 1e-300)) if self.mapped else tolerance
        return ((x_logical >= -tolerance) & (x_logical <= self.size_x + tolerance)
                & (y_logical >= -angle_tolerance) & (y_logical <= self.size_y + angle_tolerance))

    def face_polylines(self, n_segments=64) -> dict:
        """{outer face: (N, 2) drawing-plane polyline [m]}: rays (y_lo / y_hi) and arcs (x_lo / x_hi) when mapped; a
        line: its two end points (x_lo / x_hi) as ticks across the strip of extent()."""
        if self.line:
            half = 0.5 * self.size_x
            return {face: np.array([[r, -half], [r, half]])
                    for face, r in (('x_lo', self.radius_min), ('x_hi', self.radius_max))}
        if not self.mapped:
            sx, sy = self.size_x, self.size_y
            return {'x_lo': np.array([[0.0, 0.0], [0.0, sy]]), 'x_hi': np.array([[sx, 0.0], [sx, sy]]),
                    'y_lo': np.array([[0.0, 0.0], [sx, 0.0]]), 'y_hi': np.array([[0.0, sy], [sx, sy]])}
        angles = np.linspace(0.0, self.size_y, max(2, int(n_segments * self.size_y / _QUARTER_TURN) + 2))
        quarter_turns = np.arange(math.ceil(self.angle_min / _QUARTER_TURN),
                                  math.floor(self.angle_max / _QUARTER_TURN) + 1) * _QUARTER_TURN - self.angle_min
        inner_turns = quarter_turns[(quarter_turns > 0.0) & (quarter_turns < self.size_y)]   # exact arc extremes
        angles = np.unique(np.concatenate((angles, inner_turns)))
        radii = np.array([0.0, self.size_x])

        def polyline(x_logical, y_logical):
            return np.column_stack(self.to_physical(x_logical, y_logical))
        return {'x_lo': polyline(np.zeros_like(angles), angles),
                'x_hi': polyline(np.full_like(angles, self.size_x), angles),
                'y_lo': polyline(radii, np.zeros(2)), 'y_hi': polyline(radii, np.full(2, self.size_y))}

    def outline(self, n_segments=64) -> np.ndarray:
        """Closed (N, 2) drawing-plane polyline [m] of the window boundary (a line: the strip of extent())."""
        if self.line:
            x0, x1, y0, y1 = self.extent()
            return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]])
        faces = self.face_polylines(n_segments)
        return np.concatenate((faces['y_lo'], faces['x_hi'], faces['y_hi'][::-1], faces['x_lo'][::-1],
                               faces['y_lo'][:1]))

    def extent(self) -> tuple:
        """(x_min, x_max, y_min, y_max) [m] of the window in the drawing plane (the sector's bounding box; a line: the
        strip |y| <= size_x / 2 about its x axis, so previews and line profiles get a finite height)."""
        if self.line:
            return float(self.radius_min), float(self.radius_max), -0.5 * float(self.size_x), 0.5 * float(self.size_x)
        if not self.mapped:
            return 0.0, float(self.size_x), 0.0, float(self.size_y)
        points = self.outline()
        return (float(points[:, 0].min()), float(points[:, 0].max()), float(points[:, 1].min()),
                float(points[:, 1].max()))

    def logical_bounds(self, box) -> tuple:
        """Logical (x_lo, x_hi, y_lo, y_hi) window range, clipped to the window, covering the drawing-plane box (x0, y0,
        x1, y1) [m]: r from its nearest point to its farthest corner, the angle over its corners; the whole angle
        range for a box that holds the origin or lies across the cut of to_logical's angles (the seam of a full
        ring, the ray opposite a sector, the -y axis of a spherical window): an upper bound."""
        if not self.mapped:
            raise ValueError('logical_bounds maps polar / spherical windows; Cartesian boxes are already logical')
        x0, y0, x1, y1 = (float(value) for value in box)
        if self.line:   # the box's x range; the one cell across whole
            return (min(max(x0 - self.radius_min, 0.0), self.size_x), min(max(x1 - self.radius_min, 0.0), self.size_x),
                    0.0, self.size_y)
        corners_x, corners_y = np.array([x0, x1, x1, x0]), np.array([y0, y0, y1, y1])
        nearest = math.hypot(min(max(0.0, x0), x1), min(max(0.0, y0), y1))
        farthest = float(np.max(np.hypot(corners_x, corners_y)))
        if x0 <= 0.0 <= x1 and y0 <= 0.0 <= y1:
            angle_lo, angle_hi = 0.0, self.size_y
        else:
            _, angles = self.to_logical(corners_x, corners_y)
            angle_lo, angle_hi = float(angles.min()), float(angles.max())
            if angle_hi - angle_lo > math.pi * (1.0 - 1e-9):   # a box beside the origin subtends < pi: it is cut
                angle_lo, angle_hi = 0.0, self.size_y

        def clip(value, size):
            return min(max(value, 0.0), size)
        return (clip(nearest - self.radius_min, self.size_x), clip(farthest - self.radius_min, self.size_x),
                clip(angle_lo, self.size_y), clip(angle_hi, self.size_y))

    def zero_area_faces(self) -> tuple:
        """Outer faces without area (their BCs do nothing): the origin x_lo (radius_min 0), spherical axis faces (a
        line: the centre x_lo of a cylinder / sphere with radius_min 0; y_lo / y_hi are no faces of a 1D model)."""
        if self.line:
            return ('x_lo',) if self.kind != 'cartesian' and self.radius_min == 0.0 else ()
        if not self.mapped:
            return ()
        faces = ('x_lo',) if self.radius_min == 0.0 else ()
        if self.axisymmetric:
            faces += (('y_lo',) if abs(self.angle_min) <= AXIS_ANGLE_SNAP else ()) + (
                ('y_hi',) if abs(self.angle_max - math.pi) <= AXIS_ANGLE_SNAP else ())
        return faces


def domain_map(spec, parameters) -> DomainMap:
    """Evaluated DomainMap of the spec; ValueError (ExpressionError included) for a bad size or coordinates value, a
    spherical 3D model, radius_min < 0, an angle range beyond 2 pi (polar) / 0..pi (spherical) or an angle_wrap off a
    polar domain; size_y null: the 1D line map (_line_domain_map). Polar + size_z = a cylindrical (r, phi, z) sector
    (symmetry 2.21): the map is the (r, phi) plane, z passes through."""
    size_x, size_y = domain_size(spec, parameters)
    kind = spec.domain.coordinates
    if kind not in DOMAIN_COORDINATES:
        raise ValueError(f"domain coordinates must be one of {', '.join(DOMAIN_COORDINATES)}, got {short_repr(kind)}")
    angle_wrap = spec.domain.angle_wrap
    if angle_wrap not in ANGLE_WRAPS:
        raise ValueError(f"domain angle_wrap must be one of {', '.join(ANGLE_WRAPS)}, got {short_repr(angle_wrap)}")
    if angle_wrap != 'none' and kind != 'polar':
        raise ValueError(f"domain angle_wrap {angle_wrap!r} joins the angle faces of a polar domain, not of a {kind} "
                         "one: set it to 'none'")
    if spec.domain.size_y is None:
        return _line_domain_map(spec, parameters, kind, size_x, size_y)
    if kind == 'cartesian':
        return DomainMap(kind, size_x, size_y)
    if spec.domain.size_z is not None and kind != 'polar':
        raise ValueError(f"domain coordinates '{kind}' need a 2D model: clear size_z (a 3D model takes cartesian, or "
                         'polar = a cylindrical (r, phi, z) sector)')
    radius_min = evaluate_scalar(spec.domain.radius_min, parameters)
    angle_min = evaluate_scalar(spec.domain.angle_min, parameters)
    if not radius_min >= 0.0:
        raise ValueError(f'domain radius_min must be >= 0 m, got {radius_min:g}')
    if kind == 'polar' and size_y > 2.0 * math.pi + AXIS_ANGLE_SNAP:
        raise ValueError(f'a polar domain spans at most 2 pi in phi: size_y = {size_y:.6g} rad (> 6.283185)')
    if kind == 'spherical' and (angle_min < -AXIS_ANGLE_SNAP or angle_min + size_y > math.pi + AXIS_ANGLE_SNAP):
        raise ValueError(f'a spherical domain needs 0 <= theta <= pi: angle_min = {angle_min:.6g} rad, angle_min + '
                         f'size_y = {angle_min + size_y:.6g} rad')
    return DomainMap(kind, size_x, size_y, radius_min, angle_min, angle_wrap)


def _line_domain_map(spec, parameters, kind, size_x, size_y) -> DomainMap:
    """DomainMap of a 1D model (size_y null); ValueError with size_z set, an angle_wrap, angle_min != 0, radius_min < 0
    or radius_min != 0 on a slab."""
    domain = spec.domain
    if domain.size_z is not None:
        raise ValueError('a 1D model (size_y null) has no size_z: clear it, or set size_y for a 3D model')
    if domain.angle_wrap != 'none':
        raise ValueError(f"a 1D model spans the whole angle: set angle_wrap 'none', got {domain.angle_wrap!r}")
    angle_min = evaluate_scalar(domain.angle_min, parameters)
    if angle_min != 0.0:
        raise ValueError(f'a 1D model spans the whole angle: set angle_min 0, got {angle_min:g} rad')
    radius_min = evaluate_scalar(domain.radius_min, parameters)
    if not radius_min >= 0.0:
        raise ValueError(f'domain radius_min must be >= 0 m, got {radius_min:g}')
    if kind == 'cartesian' and radius_min != 0.0:
        raise ValueError(f'a 1D slab runs from x = 0 to size_x: radius_min applies to polar / spherical 1D models, got '
                         f'{radius_min:g} m')
    return DomainMap(kind, size_x, size_y, radius_min, line=True)


def domain_extent(spec, parameters) -> tuple:
    """(x_min, x_max, y_min, y_max) [m] of the physical window in the drawing plane: (0, size_x, 0, size_y) on a
    Cartesian grid, the sector's bounding box on a polar / spherical one; ValueError as domain_map."""
    return domain_map(spec, parameters).extent()


def _resolve_object_values(obj, parameters, folder='') -> dict:
    """Evaluate one object's params (resolve_values checks types and r, a, b > 0) and check its shape; z0 / z1 come
    back sorted when both are set; a sheet gets its 'polygon', a CAD solid its file (relative to folder, '' = the
    working directory) read by gmsh (_resolve_cad)."""
    kind = GEOMETRY_KINDS.get(obj.kind)
    if kind is None:
        raise ValueError(f"unknown geometry kind {obj.kind!r}; valid: {', '.join(GEOMETRY_KINDS)}")
    if not isinstance(obj.params, dict):
        raise ValueError(f'params must be a dict, got {short_repr(obj.params)}')
    values = dict(resolve_values(kind.params, obj.params, parameters))
    if values.get('z0') is not None and values.get('z1') is not None:
        z0, z1 = sorted((values['z0'], values['z1']))
        if z0 == z1:
            raise ValueError(f"{kind.name} has zero thickness along {values.get('axis') or 'z'} "
                             f"(z0 = z1 = {z0:g} m)")
        values.update(z0=z0, z1=z1)
    if kind.name in ('rectangle', 'box', 'rounded_rectangle'):
        x0, x1 = sorted((values['x0'], values['x1']))
        y0, y1 = sorted((values['y0'], values['y1']))
        if x0 == x1 or y0 == y1:
            raise ValueError(f'{kind.name} has zero width or height (x from {x0:g} to {x1:g} m, '
                             f'y from {y0:g} to {y1:g} m)')
        values.update(x0=x0, y0=y0, x1=x1, y1=y1)
        half_side = 0.5 * min(x1 - x0, y1 - y0)
        if kind.name == 'rounded_rectangle' and values['r'] > half_side * (1.0 + _RADIUS_SLACK):
            raise ValueError(f"rounded_rectangle corner radius r = {values['r']:g} m exceeds half the shorter side "
                             f"({half_side:g} m)")
        if kind.name == 'rounded_rectangle':   # a stadium / circle typed with rounded corners stays one exactly
            values['r'] = min(values['r'], half_side)
    elif kind.name == 'polygon' and len(values['points']) < 3:
        raise ValueError(f"polygon needs at least 3 points, got {len(values['points'])}")
    elif kind.name == 'polygon' and _points_on_one_line(values['points']):
        raise ValueError('polygon has zero area (all vertices lie on one line)')
    elif kind.name == 'polygon':
        _round_corners(values)
    elif kind.name == SPLINE_KIND:
        _resolve_spline(values)
    elif kind.name == POLAR_CURVE_KIND:
        _resolve_polar_curve(values, parameters)
    elif kind.name == 'line' and values['x0'] == values['x1'] and values['y0'] == values['y1']:
        raise ValueError(f"line has zero length (both ends at ({values['x0']:g}, {values['y0']:g}) m)")
    elif kind.composite:
        empty_param = next((param.name for param in kind.params
                            if param.kind == 'names' and '' in values.get(param.name, ())), None)
        if empty_param is not None:
            raise ValueError(f'{empty_param}: empty object name')
        if not composite_inputs(kind, values):
            raise ValueError('array needs a base object (base)' if kind.name == 'array'
                             else f'{kind.name} needs at least one input object')
        if kind.name == 'array':
            _check_array(values)
    elif kind.name == SHEET_KIND:
        _resolve_sheet(values)
    elif kind.name == CAD_KIND:
        _resolve_cad(values, folder)
    if kind.name in PRISM_KINDS:
        _check_prism_3d(kind.name, values)
    return values


def _round_corners(values):
    """Round a polygon's corners in place (nothing for radius 0): values['corner_points'] = its vertices, ['corner_radii']
    = the radius [m] of each, ['points'] = the outline with chords on the arcs. ValueError naming the corner and the
    largest radius when arcs do not fit on an edge."""
    corners, radii = values['points'], values.get('corner_radii')
    single = values.get('corner_radius') or 0.0
    if radii:
        if single:
            raise ValueError('set corner_radius (every corner) or corner_radii (one per vertex), not both')
        if len(radii) != len(corners):
            raise ValueError(f'corner_radii has {len(radii)} values for {len(corners)} points; it needs one per point')
    else:
        radii = [single] * len(corners)
    if not any(radii):
        return
    points, radii = np.asarray(corners, dtype=np.float64), np.asarray(radii, dtype=np.float64)
    _, _, lengths, turning, reach = _corner_geometry(points, radii)
    if _polygon_crosses_itself(points):
        raise ValueError('a polygon with rounded corners must not cross itself')
    back = np.flatnonzero((np.abs(turning) > math.pi - 1e-6) & (radii > 0.0))
    if back.size:
        raise ValueError(f'corner {int(back[0]) + 1} turns back on itself and cannot be rounded')
    needed = reach + np.roll(reach, -1)   # of the edge from corner i to i + 1
    if np.any(needed > lengths * (1.0 + _RADIUS_SLACK)):
        edge = int(np.argmax(needed / lengths))
        ends = [edge, (edge + 1) % len(points)]
        corner, other = ends if reach[ends[0]] >= reach[ends[1]] else ends[::-1]
        taken = np.tan(0.5 * np.abs(turning))
        text = (f'corner {corner + 1} at ({points[corner][0]:g}, {points[corner][1]:g}) m: the radius '
                f'{radii[corner]:.6g} m is too large for its edge to corner {other + 1} ({lengths[edge]:.6g} m long)')

        def at_most(radius):   # rounded down: the value given fits
            return f'{(1.0 - 1e-5) * radius:.6g} m'
        if single:
            raise ValueError(f'{text}; the largest corner_radius of this polygon is '
                             f'{at_most(single * float(np.min(lengths[needed > 0.0] / needed[needed > 0.0])))}')
        largest = min(lengths[near] - reach[neighbour] for near, neighbour in (
            (corner, (corner + 1) % len(points)), (corner - 1, corner - 1))) / taken[corner]
        if largest > 0.0:
            raise ValueError(f'{text}; beside the radii of its neighbours the largest here is {at_most(largest)}')
        raise ValueError(f'{text}, where the radius of corner {other + 1} is too large as well; equal radii at both can '
                         f'be {at_most(lengths[edge] / (taken[corner] + taken[other]))}')
    values['corner_points'] = [(float(x), float(y)) for x, y in corners]
    values['corner_radii'] = radii.tolist()
    pieces = rounded_polygon_pieces(values)
    if _polygon_crosses_itself(np.array(_sampled_pieces(pieces, 0.2))):
        corner = int(np.argmax(reach))
        raise ValueError(f'the rounded corners run into another part of the outline (the arc of corner {corner + 1} takes '
                         f'the most, {reach[corner]:.6g} m of both its edges); lower the radius')
    values['points'] = _sampled_pieces(pieces, _ARC_STEP)


def _resolve_spline(values):
    """Sample a spline's curve in place: values['control_points'] = the spec points, values['points'] = the closed
    polygon of its chords (the through points exact; `segments` per span, or as few as keep within `tolerance`),
    values['curvature_radius'] = the smallest curvature radius [m] at the samples (inf: straight) and the entries of
    _note_chords; ValueError for < 3 points, zero area, a repeated point or too many vertices."""
    points, tolerance = values['points'], values.get('tolerance')
    if len(points) < 3:
        raise ValueError(f'spline needs at least 3 points, got {len(points)}')
    if _points_on_one_line(points):
        raise ValueError('spline has zero area (all points lie on one line)')
    segments = int(values['segments'])
    if tolerance is None and len(points) * segments > SPLINE_MAX_VERTICES:
        raise ValueError(f'spline has {len(points)} points x {segments} segments = {len(points) * segments} vertices, '
                         f'more than {SPLINE_MAX_VERTICES}; lower segments')
    vertices, radius, error, area = spline_vertices(points, values['curve'], segments, tolerance)
    values['control_points'] = [(float(x), float(y)) for x, y in points]
    values['points'] = [(float(x), float(y)) for x, y in vertices]
    values['curvature_radius'] = radius
    _note_chords(values, vertices, error, area)


def _note_chords(values, vertices, error, area):
    """What validation says of a sampled curve: values['chord_error'] = the largest distance [m] of the curve from its
    chords, ['chord_area'] = the area [m^2] between them without sign, ['chord_lengths'] = (shortest, longest) [m]."""
    lengths = np.hypot(*(np.roll(vertices, -1, axis=0) - vertices).T)
    values.update(chord_error=error, chord_area=area, chord_lengths=(float(lengths.min()), float(lengths.max())))


def spline_vertices(points, curve, segments, tolerance=None) -> tuple:
    """(float64 (n, 2) vertices, smallest curvature radius [m] at them (inf: none curved), largest distance [m] of the
    curve from its chords, area [m^2] between them) of the closed spline of the points: 'through_points' a centripetal
    Catmull-Rom spline (span i from point i to i + 1 as a cubic Hermite with the Barry-Goldman tangents, so every point
    is a vertex), 'b_spline' a uniform cubic B-spline (span i weighs points i - 1 .. i + 2). `segments` chords per span
    at equal steps of its parameter, or with a tolerance [m] as few as keep within it. Vectorised over spans and
    samples; ValueError for a point equal to the next one or an unknown curve."""
    control = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if curve not in SPLINE_CURVES:
        raise ValueError(f"spline curve must be one of {', '.join(SPLINE_CURVES)}, got {curve!r}")
    segments = int(segments)
    if segments < 2:
        raise ValueError(f'spline segments must be >= 2, got {segments}')
    previous, following, after = (np.roll(control, shift, axis=0) for shift in (1, -1, -2))
    chords = np.hypot(*(following - control).T)
    scale = float(np.abs(control).max()) or 1.0
    repeated = np.flatnonzero(chords <= 1e-12 * scale)
    if len(repeated):
        index = int(repeated[0])
        raise ValueError(f'spline point {index + 1} repeats point {(index + 1) % len(control) + 1}; remove it')
    if curve == 'through_points':
        root = np.sqrt(chords)   # centripetal knot steps |P(i+1) - P(i)|^(1/2)
        dt0, dt1, dt2 = np.roll(root, 1)[:, None], root[:, None], np.roll(root, -1)[:, None]
        tangent_start = dt1 * ((control - previous) / dt0 - (following - previous) / (dt0 + dt1)
                               + (following - control) / dt1)
        tangent_end = dt1 * ((following - control) / dt1 - (after - control) / (dt1 + dt2) + (after - following) / dt2)
        stack = np.stack([control, tangent_start, following, tangent_end], axis=1)   # (n, 4, 2) Hermite data
    else:
        stack = np.stack([previous, control, following, after], axis=1)

    def at(t, order=0):   # t: number of the span + the parameter 0 .. 1 in it
        span = np.floor(t).astype(np.int64)
        return np.einsum('mk,mkd->md', _spline_weights(curve, t - span)[order], stack[span % len(control)])

    if tolerance is None:
        s = np.arange(segments, dtype=np.float64) / segments
        vertices, velocity, acceleration, middle = (
            np.einsum('mk,nkd->nmd', weights, stack).reshape(-1, 2)
            for weights in (*_spline_weights(curve, s), _spline_weights(curve, s + 0.5 / segments)[0]))
        through = slice(None, None, segments)
    else:
        start = np.arange(len(control) * _SPLINE_STARTS + 1) / _SPLINE_STARTS
        t, error, area, _ = place_chords(at, start, cuts=start[::_SPLINE_STARTS], tolerance=tolerance,
                                         most=SPLINE_MAX_VERTICES)
        vertices, velocity, acceleration = (at(t[:-1], order) for order in range(3))
        through = t[:-1] == np.floor(t[:-1])
    if curve == 'through_points':
        vertices[through] = control   # span starts: the through points exactly
    if tolerance is None:
        ends = np.roll(vertices, -1, axis=0)
        off = distance_from_chords(middle, vertices, ends)
        error, area = float(off.max()), float(off @ np.hypot(*(ends - vertices).T)) * 2.0 / 3.0
    speed = np.hypot(velocity[:, 0], velocity[:, 1])
    turning = np.abs(velocity[:, 0] * acceleration[:, 1] - velocity[:, 1] * acceleration[:, 0])
    curved = turning > 1e-12 * np.maximum(speed, 1e-300) * np.max(np.hypot(*acceleration.T))
    radius = float(np.min(speed[curved] ** 3 / turning[curved])) if curved.any() else math.inf
    return vertices, radius, error, area


def _spline_weights(curve, s) -> tuple:
    """(m, 4) weights of the four vectors of a span at its parameters s (m,): of the position, its first and its second
    derivative."""
    s2, s3 = s * s, s * s * s
    if curve == 'through_points':
        return (np.column_stack([2.0 * s3 - 3.0 * s2 + 1.0, s3 - 2.0 * s2 + s, -2.0 * s3 + 3.0 * s2, s3 - s2]),
                np.column_stack([6.0 * s2 - 6.0 * s, 3.0 * s2 - 4.0 * s + 1.0, -6.0 * s2 + 6.0 * s,
                                 3.0 * s2 - 2.0 * s]),
                np.column_stack([12.0 * s - 6.0, 6.0 * s - 4.0, 6.0 - 12.0 * s, 6.0 * s - 2.0]))
    rest = 1.0 - s
    return (np.column_stack([rest ** 3, 3.0 * s3 - 6.0 * s2 + 4.0, -3.0 * s3 + 3.0 * s2 + 3.0 * s + 1.0, s3]) / 6.0,
            np.column_stack([-rest * rest, 3.0 * s2 - 4.0 * s, -3.0 * s2 + 2.0 * s + 1.0, s2]) * 0.5,
            np.column_stack([rest, 3.0 * s - 2.0, 1.0 - 3.0 * s, s]))


def _resolve_polar_curve(values, parameters):
    """Sample r(phi) in place: values['points'] = the closed polygon of its chords, vertices on the curve, values['r']
    the text of the formula, values['segments'] the number of chords, values['equal_parts'] into how many equal turns
    they divide (0: a circle), values['curvature_radius'] the smallest one of the polygon [m], its corners left out, and
    the entries of _note_chords; ValueError where r is not finite or not > 0, jumps between 2 pi and 0, or the chords
    miss the shape."""
    expression, segments, tolerance = values['r'], int(values['segments']), values.get('tolerance')

    def radius(phi):
        return np.broadcast_to(np.asarray(expression.evaluate({**parameters, 'phi': phi}), dtype=np.float64),
                               phi.shape)

    phi = (np.arange(-1, _POLAR_SAMPLES + 1) + OFF_ORIGIN) * (2.0 * math.pi / _POLAR_SAMPLES)
    phi[0], phi[-1] = 0.0, 2.0 * math.pi
    radii = radius(phi)
    for wrong, problem in ((~np.isfinite(radii), 'is not finite'), (~(radii > 0.0), 'must be greater than 0')):
        if wrong.any():
            index = int(np.argmax(wrong))
            raise ValueError(f'r(phi) {problem}: {expression.text} = {radii[index]:g} m at phi = {phi[index]:.6g} rad')
    mean_radius = float(radii[:-1].mean())
    if abs(radii[-1] - radii[0]) > _POLAR_JUMP * mean_radius:
        raise ValueError(f'r(phi) does not close: {expression.text} = {radii[0]:.9g} m at phi = 0 but '
                         f'{radii[-1]:.9g} m at 2 pi; use whole numbers of periods, e.g. an integer n in cos(n*phi)')
    largest, smallest = float(radii.max()), float(radii.min())
    parts = rotation_count(radius, phi[1:-1], radii[1:-1])
    if parts:
        ends, radii, error, area, corners = _polar_chords(radius, parts, segments, tolerance, mean_radius)
    else:   # a circle
        if tolerance is not None:
            segments = max(math.ceil(math.pi / math.acos(max(1.0 - tolerance / largest, 0.0))), _POLAR_LEAST)
            refuse_many_chords(segments, POLAR_CURVE_MOST, tolerance)
        step = 2.0 * math.pi / segments
        ends, corners = np.arange(segments) * step, np.zeros(segments, dtype=bool)
        radii, error = radius(ends), largest * (1.0 - math.cos(0.5 * step))
        area = 0.5 * segments * largest ** 2 * (step - math.sin(step))
    segments, turned = len(ends), math.radians(values['angle'])
    vertices = _polar_points(radii, ends + turned)
    following = np.roll(vertices, -1, axis=0)
    steps = np.diff(ends, append=2.0 * math.pi)   # dents too fine for the samples above show between the chord ends
    probes = (ends + np.multiply.outer(_POLAR_PROBES, steps)).ravel()
    count = len(_POLAR_PROBES)
    error = max(error, float(distance_from_chords(_polar_points(radius(probes), probes + turned),
                                                  np.tile(vertices, (count, 1)), np.tile(following, (count, 1))).max()))
    if not error <= _POLAR_MISSED * (largest - smallest) + 2.0 * largest * (1.0 - math.cos(math.pi / segments)):
        raise ValueError(f'{segments} chords miss the shape of r(phi): they leave the curve by up to {error:.3g} m, '
                         f'while r varies by {largest - smallest:.3g} m; '
                         + ('raise segments to at least 10 per period of the formula' if tolerance is None
                            else 'lower tolerance'))
    chords, before = following - vertices, vertices - np.roll(vertices, 1, axis=0)
    lengths = np.hypot(chords[:, 0], chords[:, 1])
    turns = np.abs(np.arctan2(before[:, 0] * chords[:, 1] - before[:, 1] * chords[:, 0],
                              np.sum(before * chords, axis=1)))
    radius_there = 0.5 * (lengths + np.roll(lengths, 1)) / np.maximum(turns, 1e-300)
    values['points'] = [(x, y) for x, y in (vertices + np.array([values['cx'], values['cy']])).tolist()]
    values.update(r=expression.text, segments=segments, equal_parts=parts,
                  curvature_radius=float(np.min(radius_there[~corners], initial=math.inf)))
    _note_chords(values, vertices, error, area)


def _polar_points(radii, angles):
    """(n, 2) points [m] about the centre."""
    return radii[:, None] * np.column_stack([np.cos(angles), np.sin(angles)])


def _polar_chords(radius, parts, segments, tolerance, mean_radius) -> tuple:
    """(angles of the chord ends, radii there, largest distance [m], area [m^2] between curve and chords, bool per end
    at a corner) of the curve radius(phi), which repeats `parts` times in one turn: each part gets the same chords, so
    that the drawing is as symmetric as the formula, `segments` in all or a few more."""
    part = 2.0 * math.pi / parts
    pieces = math.ceil(_POLAR_LEAST / parts)   # cut at equal angles: a polygon at least, and ends on the mirror axes
    each = math.ceil(max(_POLAR_SAMPLES / parts, _POLAR_LEAST_SAMPLES) / pieces)
    start = np.arange(pieces * each + 1) * (part / (pieces * each))
    try:
        t, error, area, corners = place_chords(
            lambda phi: _polar_points(radius(phi), phi), start, cuts=start[::each], count=math.ceil(segments / parts),
            tolerance=tolerance, most=POLAR_CURVE_MOST // parts, least_error=LEAST_ERROR * mean_radius)
    except ValueError as exc:
        raise ValueError(f'r(phi) repeats {parts} times in one turn, and each part gets the same chords: {exc}'
                         if parts > 1 else str(exc)) from None
    near = np.array([2.0 * math.pi - _POLAR_SEAM * part, 0.0, _POLAR_SEAM * part])   # a corner at phi = 0
    corners[0] = corner_at(_polar_points(radius(near), near))
    phi = np.add.outer(np.arange(parts) * part, t[:-1]).ravel()
    return phi, np.tile(radius(t[:-1]), parts), error, area * parts, np.tile(corners[:-1], parts)


def _resolve_sheet(values):
    """Add a sheet's 'polygon' [(u, v), ...] [m] in its plane axes: the rectangle's sorted corners counter-clockwise or
    the points; ValueError for a zero-size rectangle or a polygon with < 3 vertices, zero area or crossing edges."""
    if values['shape'] == 'rectangle':
        x0, x1 = sorted((values['x0'], values['x1']))
        y0, y1 = sorted((values['y0'], values['y1']))
        if x0 == x1 or y0 == y1:
            raise ValueError(f'sheet rectangle has zero width or height (first axis {x0:g} .. {x1:g} m, second '
                             f'{y0:g} .. {y1:g} m)')
        values.update(x0=x0, y0=y0, x1=x1, y1=y1, polygon=[(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
        return
    points = values['points']
    if len(points) < 3:
        raise ValueError(f'sheet polygon needs at least 3 points, got {len(points)}')
    if _points_on_one_line(points):
        raise ValueError('sheet polygon has zero area (all vertices lie on one line)')
    if _polygon_crosses_itself(np.asarray(points, dtype=np.float64)):
        raise ValueError('sheet polygon crosses itself; sheets need a simple polygon')
    values['polygon'] = [(float(u), float(v)) for u, v in points]


def cad_file_path(file, folder='') -> str:
    """Absolute path of a cad_solid file: as given when absolute, else relative to folder (the model file's,
    ModelSpec.source_folder; '' = the working directory)."""
    return os.path.abspath(os.path.join(folder or os.getcwd(), os.path.expanduser(file)))


def _resolve_cad(values, folder):
    """Add a CAD solid's absolute 'path', 'n_volumes' (solids in the file), 'file_stamp' (size:mtime) and the bounding
    box x0, y0, z0, x1, y1, z1 [m] of the chosen volume(s) (gmsh's bounds, scaled and moved: fem.gmsh3d.CadImport.model_bounds); ValueError
    for a missing or unreadable file, an unknown extension, a path gmsh's .geo cannot hold or a volume number beyond
    the file's solids."""
    from ..fem.gmsh3d import CAD_EXTENSIONS, CadImport
    file = values['file']
    if not file.strip():
        raise ValueError('file: give the path of a STEP / IGES / BREP file')
    path = cad_file_path(file, folder)
    if os.path.splitext(path)[1].lower() not in CAD_EXTENSIONS:
        raise ValueError(f"file {file!r}: the extension must be one of {', '.join(CAD_EXTENSIONS)}")
    if not os.path.isfile(path):
        where = f"the model file's folder {folder}" if folder else 'the working directory (no model file)'
        raise ValueError(f'file {file!r} not found at {path} (relative paths start at {where})')
    if '"' in path or not path.isascii():
        raise ValueError(f'file {path!r}: gmsh needs an ASCII path without double quotes; move or rename the file')
    try:
        bounds = CadImport(path, values['scale'], (values['x'], values['y'], values['z'])).model_bounds()
    except (RuntimeError, OSError) as exc:
        raise ValueError(f'file {file!r}: {exc}') from None
    count = len(bounds)
    if values['volume'] > count:
        raise ValueError(f"volume {values['volume']}: {file!r} holds {count} solid{'s' if count > 1 else ''} "
                         f'(1 .. {count}, or 0 for all)')
    chosen = bounds if values['volume'] == 0 else bounds[values['volume'] - 1:values['volume']]
    low, high = chosen[:, :3].min(axis=0), chosen[:, 3:].max(axis=0)
    status = os.stat(path)   # in the values, so the element-mesh reuse key follows edits of the file
    values.update(path=path, n_volumes=count, file_stamp=f'{status.st_size}:{status.st_mtime_ns}',
                  **{f'{axis}0': float(low[k]) for k, axis in enumerate('xyz')},
                  **{f'{axis}1': float(high[k]) for k, axis in enumerate('xyz')})


def _check_array(values):
    """ValueError unless an array's counts fit: pitch_z set when nz > 1, at most ARRAY_MAX_COPIES copies."""
    if values['nz'] > 1 and values.get('pitch_z') is None:
        raise ValueError(f"nz = {values['nz']} copies along z need pitch_z (the displacement between them)")
    n_copies = values['nx'] * values['ny'] * values['nz']
    if n_copies > ARRAY_MAX_COPIES:
        raise ValueError(f'array of {n_copies} copies exceeds the limit of {ARRAY_MAX_COPIES}; split it or use a '
                         f'coarser pitch')


def _array_copies(name, values, shapes) -> dict:
    """{name: ResolvedShape} of every new shape of array `name` (resolved base in shapes): copy (i, j, k) of the base
    moved by (i pitch_x, j pitch_y, k pitch_z) named '<array>[i,j]' ('<array>[i,j,k]' when nz > 1; composite bases
    also copy their inputs, '<input>@<copy name>'), post-order; sets values['inputs'] = the copies, base first, i
    fastest, then j, then k."""
    n_x, n_y, n_z = values['nx'], values['ny'], values['nz']
    pitch_x, pitch_y, pitch_z = values['pitch_x'], values['pitch_y'], values.get('pitch_z') or 0.0
    added, inputs = {}, []
    for k in range(n_z):
        for j in range(n_y):
            for i in range(n_x):
                if i == j == k == 0:
                    inputs.append(values['base'])
                    continue
                copy_name = f'{name}[{i},{j}]' if n_z == 1 else f'{name}[{i},{j},{k}]'
                offset = (i * pitch_x, j * pitch_y, k * pitch_z)
                inputs.append(_moved_copy(values['base'], shapes, offset, copy_name, copy_name, added))
    values['inputs'] = inputs
    return added


def _varied_counts(params, parameters) -> dict:
    """Checked nx, ny, nz of an array of varying copies: parameters only, no copy index."""
    counts = [param for param in GEOMETRY_KINDS[VARIED_KIND].params if param.name in ('nx', 'ny', 'nz')]
    names = {param.name for param in counts}
    return resolve_values(counts, {name: raw for name, raw in params.items() if name in names}, parameters)


def _copy_indices(counts, centre) -> list:
    """[values of i, values of j, values of k]: 0, 1, 2, ... or, centred, -(n - 1) / 2 ... (n - 1) / 2."""
    return [[index - (0.5 * (counts[name] - 1) if centre else 0.0) for index in range(counts[name])]
            for name in ('nx', 'ny', 'nz')]


def _copy_namespace(parameters, index, definitions) -> dict:
    """The parameters with i, j, k = index and the definitions [(name, expression text)] evaluated there."""
    namespace = {**parameters, **dict(zip(COPY_INDICES, index))}
    for name, text in definitions:
        try:
            namespace[name] = evaluate_scalar(text, namespace)
        except ExpressionError as exc:
            raise ValueError(f"define: copy {_index_text(index)}: {name}: {exc}") from exc
    return namespace


def _index_text(index) -> str:
    return '(' + ', '.join(f'{value:g}' for value in index) + ')'


def _indices_read(raw, reach) -> frozenset:
    """The names of reach (copy index or definition -> the copy indices behind it) an expression or a (nested) list of
    them reads, as copy indices."""
    if isinstance(raw, (list, tuple)):
        return frozenset().union(*(_indices_read(item, reach) for item in raw))
    try:
        names = referenced_names(raw)
    except ExpressionError:   # text of a choice or a name, None
        return frozenset()
    return frozenset().union(*(reach[name] for name in names if name in reach))


def uses_copy_index(obj, parameters) -> bool:
    """True when a setting of the object reads a copy index that is no parameter of the model."""
    reach = {name: (name,) for name in COPY_INDICES if name not in parameters}
    return bool(_indices_read(list(obj.params.values()), reach))


def _varied_tree(array, objects) -> list:
    """The objects under an array of varying copies (GeometrySpecs, each once); ValueError for a cycle or another such
    array among them."""
    tree, pending = {}, [array.params['base']]
    while pending:
        name = pending.pop()
        if name == array.name:
            raise ValueError(f'composite inputs form a cycle through {name!r}')
        obj = objects.get(name)
        if obj is None or name in tree:   # unknown: reported where it is named
            continue
        if obj.kind == VARIED_KIND:
            raise ValueError(f"'{name}' is an array of varying copies as well, so i, j and k would have two meanings: "
                             "put the two indices into one array (nx, ny), or make one of them a plain array")
        tree[name] = obj
        kind = GEOMETRY_KINDS.get(obj.kind)
        if kind is not None and kind.composite and isinstance(obj.params, dict):
            pending += composite_inputs(kind, obj.params)
    return list(tree.values())


def _varied_offsets(raw, axis, indices, reads, value_at):
    """offset(position (a, b, c)) [m] of the copies along `axis`: cells of the lengths value_at(raw, index) side by side,
    each copy at the middle of its cell, 0 at the copy (or, between two, the point) of index 0; a constant length
    gives index x length exactly."""
    across = [other for other in range(3) if other != axis and COPY_INDICES[other] in reads]
    lines = {}

    def line(position):
        def length(step):
            return value_at(raw, [values[step if other == axis else position[other]]
                                  for other, values in enumerate(indices)])
        along = indices[axis]
        if COPY_INDICES[axis] not in reads:
            pitch = length(0)
            return [index * pitch for index in along]
        lengths = [length(step) for step in range(len(along))]
        places = [0.0, *itertools.accumulate(0.5 * (one + other) for one, other in itertools.pairwise(lengths))]
        if along[0] == 0.0:
            return places
        middle = 0.5 * (places[(len(places) - 1) // 2] + places[len(places) // 2])
        return [place - middle for place in places]

    def offset(position):
        key = tuple(position[other] for other in across)
        if key not in lines:
            lines[key] = line(position)
        return lines[key][position[axis]]
    return offset


def _varied_copies(array, objects, parameters, folder, failures) -> tuple:
    """(values, shapes, copies) of an array of varying copies: values['inputs'] = the names of the copies (i fastest,
    then j, then k) of the union it resolves into. shapes = the first copy under the names of the base and its parts,
    copies = {object: {name: shape}} of everything else ('<array>[i,j]', its parts '<part>@<array>[i,j]'). A copy is
    evaluated once per value of the indices its objects read, then moved. ValueError for the array's own settings;
    an object that fails for a copy is recorded in failures."""
    params = GEOMETRY_KINDS[VARIED_KIND].params
    counts = _varied_counts(array.params, parameters)
    centre = array.params.get('count_from', 'first') == 'centre'
    taken = [name for name in COPY_INDICES if name in parameters]
    if taken:
        raise ValueError(f"the model has a parameter called {taken[0]!r}, which is the number of the copy here: rename "
                         'the parameter')
    n_copies = math.prod(counts.values())
    if n_copies > VARIED_MAX_COPIES:
        raise ValueError(f'array of {n_copies} varying copies exceeds the limit of {VARIED_MAX_COPIES}')
    definitions = definition_texts(array.params.get('define', ''))
    clash = next((name for name, _ in definitions if name in parameters), None)
    if clash is not None:
        raise ValueError(f'define: {clash!r} is the name of a parameter as well: choose another name')
    indices = _copy_indices(counts, centre)
    first = _copy_namespace(parameters, [axis[0] for axis in indices], definitions)
    values = resolve_values(params, array.params, first)
    if not values['base']:
        raise ValueError('array needs a base object (base)')
    if counts['nz'] > 1 and values['pitch_z'] is None:
        raise ValueError(f"nz = {counts['nz']} copies along z need pitch_z (0 where the base places itself by k)")
    tree = _varied_tree(array, objects)

    reach = {name: frozenset((name,)) for name in COPY_INDICES}
    for name, text in definitions:
        reach[name] = _indices_read(text, reach)
    by_name = {param.name: param for param in params}

    def value_at(name, index):
        try:
            return resolve_values((by_name[name],), {name: array.params[name]},
                                  _copy_namespace(parameters, index, definitions))[name]
        except ValueError as exc:
            raise ValueError(f'copy {_index_text(index)}: {exc} ({name} = {array.params[name]!r})') from exc

    offsets = [_varied_offsets(name, axis, indices, _indices_read(array.params[name], reach), value_at)
               if array.params.get(name) is not None and count > 1 else (lambda position: 0.0)
               for axis, (name, count) in enumerate(zip(('pitch_x', 'pitch_y', 'pitch_z'), counts.values()))]
    read = _indices_read([raw for obj in tree for raw in obj.params.values()], reach)
    omitted = _indices_read(array.params.get('leave_out', 0.0), reach)
    resolved, left_out, places = {}, {}, {}
    shapes, copies, inputs, added = {}, {}, [], {}
    shown = 2 if counts['nz'] == 1 else 3
    for position in itertools.product(*(range(counts[name]) for name in ('nz', 'ny', 'nx'))):
        position = position[::-1]
        index = [axis[place] for axis, place in zip(indices, position)]
        if array.params.get('leave_out', 0.0) != 0.0:
            key = tuple(value for name, value in zip(COPY_INDICES, index) if name in omitted)
            if key not in left_out:
                left_out[key] = value_at('leave_out', index) != 0.0
            if left_out[key]:
                continue
        key = tuple(value for name, value in zip(COPY_INDICES, index) if name in read)
        if key not in resolved:
            problems = {}
            resolved[key] = _resolve_objects(tree, objects, _copy_namespace(parameters, index, definitions), folder,
                                             problems)
            if problems:
                failures.update({name: _copy_problem(array, objects[name], index[:shown], message)
                                 for name, message in problems.items()})
                raise ValueError(f"input object {values['base']!r} failed")
            problem = _input_problem([values['base']], resolved[key][0])
            if problem is not None:
                raise ValueError(problem + _domain_names(objects, array.name) if problem.endswith(': ') else problem)
        offset = tuple(along(position) for along in offsets)
        same = places.setdefault((key, offset), index)
        if same is not index:
            raise ValueError(f'copies {_index_text(same[:shown])} and {_index_text(index[:shown])} are the same shape in '
                             'the same place: set the pitch, or let the base place itself by i, j or k')
        copy_shapes, copy_copies = resolved[key]
        if not inputs:   # the first copy keeps the names of the objects, as the base of a plain array does
            moved = {}
            for name in copy_shapes:
                _moved_copy(name, copy_shapes, offset, name, '', moved)
            copies = {name: {item: moved[item] for item in group} for name, group in copy_copies.items()}
            inner = {item for group in copies.values() for item in group}
            shapes = {name: shape for name, shape in moved.items() if name not in inner}
            inputs.append(values['base'])
            continue
        copy_name = f"{array.name}[{','.join(f'{value:g}' for value in index[:shown])}]"
        inputs.append(_moved_copy(values['base'], copy_shapes, offset, copy_name, copy_name, added))
    if not inputs:
        raise ValueError('leave_out leaves out every copy')
    copies[array.name] = added
    return {'inputs': inputs, 'varied': True, 'n_drawn': n_copies}, shapes, copies


def _copy_problem(array, obj, index, message) -> str:
    """Error text of one object of a copy, with the expression of the setting it names."""
    name = message.partition(':')[0]
    raw = obj.params.get(name) if isinstance(obj.params, dict) else None
    return (f"copy {_index_text(index)} of '{array.name}': {message}"
            + (f' ({name} = {raw!r})' if isinstance(raw, str) else ''))


def is_array_copy(name) -> bool:
    """True for the names resolve_geometry gives array copies, printed polygons and selected parts of composites (never a
    valid object name: they hold '[' or PART_SEPARATOR)."""
    return '[' in name or PART_SEPARATOR in name


def _part_shape(name, chain, shapes) -> ResolvedShape:
    """The region of a part (object_parts) as one more resolved shape: a union, under one array an array, of the shapes
    of the part that are resolved already. Meshers read plain shapes only, so it adds nothing to the mesh."""
    found, origin, arrays = [chain[0]], chain[0], []
    for part in chain[1:]:   # the copies of a composite list their inputs in the order of the original
        kind, values = GEOMETRY_KINDS[shapes[origin].kind], shapes[origin].values
        if shapes[origin].kind == 'array' or values.get('varied'):
            arrays.append(values)
            found = [copy for node in found for copy in shapes[node].values['inputs']]
        else:
            place = composite_inputs(kind, values).index(part)
            found = [composite_inputs(kind, shapes[node].values)[place] for node in found]
        origin = part
    if len(arrays) == 1 and not arrays[0].get('varied'):   # its rasters visit each copy only near its points
        return ResolvedShape(name, 'array', {**arrays[0], 'base': found[0], 'inputs': found})
    return ResolvedShape(name, 'union', {'inputs': found})


def _moved_copy(source, shapes, offset, copy_name, suffix, added) -> str:
    """copy_name, after adding to `added` the shape `source` moved by offset (dx, dy, dz) [m]; a composite's inputs
    are moved too, as '<input>@<suffix>' (once each; no suffix: under their own names)."""
    if copy_name in added:
        return copy_name
    shape = shapes[source] if source in shapes else added[source]
    values = dict(shape.values)

    def renamed(item):
        return f'{item}@{suffix}' if suffix else item
    if GEOMETRY_KINDS[shape.kind].composite:
        for key in ('inputs', 'subtract'):
            if isinstance(values.get(key), list):
                values[key] = [_moved_copy(item, shapes, offset, renamed(item), suffix, added)
                               for item in values[key]]
        if values.get('base'):
            values['base'] = _moved_copy(values['base'], shapes, offset, renamed(values['base']), suffix, added)
    else:
        values = _moved_values(shape, offset)
    added[copy_name] = ResolvedShape(copy_name, shape.kind, values)
    return copy_name


def _moved_values(shape, offset) -> dict:
    """Values of a primitive moved by offset (dx, dy, dz) [m], each coordinate value + its axis offset (prisms along x
    / y: the plane coordinates by geometry.plane_axes, z0 / z1 along the axis)."""
    values = dict(shape.values)
    shift = dict(zip('xyz', offset))
    if shape.kind in PRISM_KINDS:
        along = _axis(values)
        first, second = _PLANE_AXES[along]
    else:   # box, cylinder_z, sphere: model coordinates
        along, first, second = 'z', 'x', 'y'
    if shape.kind in ('rectangle', 'rounded_rectangle', 'box'):
        values.update(x0=values['x0'] + shift[first], x1=values['x1'] + shift[first],
                      y0=values['y0'] + shift[second], y1=values['y1'] + shift[second])
    elif shape.kind in POLYGON_KINDS:
        values['points'] = [(point_x + shift[first], point_y + shift[second]) for point_x, point_y in values['points']]
        drawn = 'control_points' if shape.kind == SPLINE_KIND else 'corner_points'   # those of a rounded polygon
        if values.get(drawn):
            values[drawn] = [(point_x + shift[first], point_y + shift[second]) for point_x, point_y in values[drawn]]
        if shape.kind == POLAR_CURVE_KIND:
            values.update(cx=values['cx'] + shift[first], cy=values['cy'] + shift[second])
    else:   # circle, ellipse, cylinder_z, sphere
        values.update(cx=values['cx'] + shift[first], cy=values['cy'] + shift[second])
        if shape.kind == 'sphere':
            values['cz'] = values['cz'] + shift['z']
    for end in ('z0', 'z1'):
        if values.get(end) is not None:
            values[end] = values[end] + shift[along]
    return values


def array_overlap(name, resolved):
    """Warning text when neighbouring copies of resolved array `name` have overlapping bounding boxes (they may merge
    into one region), else None."""
    values = _shape(name, resolved).values
    base = values['inputs'][0]
    x0, y0, x1, y1 = bounding_box(base, resolved)
    z_lo, z_hi = z_extent(base, resolved)
    spans = (('x', x1 - x0, values['pitch_x'], values['nx']), ('y', y1 - y0, values['pitch_y'], values['ny']),
             ('z', z_hi - z_lo, values.get('pitch_z'), values['nz']))
    overlaps = [f'{axis} (bounding box {width:.4g} m, pitch_{axis} {pitch:.4g} m)'
                for axis, width, pitch, count in spans if count > 1 and width > pitch]
    if not overlaps:
        return None
    return (f"copies of '{base}' overlap along {' and '.join(overlaps)}: overlapping copies merge into one region; "
            f"raise the pitch if they should stay apart")


def varied_overlap(name, resolved):
    """Warning text when copies of resolved array of varying copies `name` overlap (bounding boxes, circles by their
    distance), so that they may merge into one region, else None."""
    copies = _shape(name, resolved).values['inputs']
    boxes = np.array([(*bounding_box(item, resolved), *z_extent(item, resolved)) for item in copies])
    round_ones = np.array([(shape.values['cx'], shape.values['cy'], shape.values['r'])
                           if (shape := resolved[item]).kind == 'circle' and is_plain(shape) else (np.nan,) * 3
                           for item in copies])
    order = np.argsort(boxes[:, 0], kind='stable')
    boxes, round_ones = boxes[order], round_ones[order]
    ends = np.searchsorted(boxes[:, 0], boxes[:, 2])   # copies that begin before each one ends along x
    slack = 1e-9 * np.max(np.abs(boxes[:, :4]))   # copies that touch
    pairs = []
    for one in range(len(copies)):
        others = np.arange(one + 1, ends[one])
        box, near = boxes[one], boxes[others]
        meet = (near[:, 0] < box[2] - slack) & (near[:, 1] < box[3] - slack) & (near[:, 3] > box[1] + slack) \
            & (near[:, 4] < box[5]) & (near[:, 5] > box[4])
        apart = np.hypot(*(round_ones[others, :2] - round_ones[one, :2]).T) >= (round_ones[others, 2]
                                                                               + round_ones[one, 2]) - slack
        pairs += [(copies[order[one]], copies[order[other]]) for other in others[meet & ~apart].tolist()]
    if not pairs:
        return None
    shown = '; '.join(f"'{one}' and '{other}'" for one, other in pairs[:3])
    return (f"{len(pairs)} pair{'s' if len(pairs) > 1 else ''} of copies overlap (bounding boxes): {shown}"
            f"{'; ...' if len(pairs) > 3 else ''}: overlapping copies merge into one region; raise the pitch if they "
            'should stay apart')


def _check_prism_3d(kind_name, values):
    """ValueError unless the prism's 3D params fit: axis x / y with both ends set; a sidewall angle in (-90, 90) deg
    with both ends and an end section that neither collapses nor (polygons) self-intersects."""
    axis, angle = values['axis'], values['sidewall_angle']
    ends_set = values.get('z0') is not None and values.get('z1') is not None
    if axis != 'z' and not ends_set:
        raise ValueError(f"axis {axis!r} needs z0 and z1, the ends along {axis} (set them beyond the domain to run "
                         f"into the PML)")
    if not angle:
        return
    if not (math.isfinite(angle) and abs(angle) < 90.0):
        raise ValueError(f'sidewall_angle must lie strictly between -90 and 90 deg, got {angle:g}')
    if not ends_set:
        raise ValueError('sidewall_angle needs z0 and z1: the taper runs from the shape as given at the lower end '
                         'to the upper one')
    top_offset = (values['z1'] - values['z0']) * math.tan(math.radians(angle))
    if kind_name in ('rectangle', 'rounded_rectangle'):
        limit = 0.5 * min(values['x1'] - values['x0'], values['y1'] - values['y0'])
    else:
        limit = {'circle': lambda: values['r'], 'ellipse': lambda: min(values['a'], values['b']),
                 **dict.fromkeys(POLYGON_KINDS, lambda: math.inf)}[kind_name]()
    if top_offset >= limit:
        raise ValueError(f'sidewall_angle {angle:g} deg collapses the {kind_name} before its top: the inward offset '
                         f'at z1 would be {top_offset:g} m and must stay below {limit:g} m; lower the angle or the '
                         f'height')
    if values.get('corner_points'):
        radii = np.asarray(values['corner_radii'])
        closed = np.flatnonzero((radii > 0.0) & (_offset_corners(values, top_offset)[1] <= 0.0))
        if closed.size:
            corner = int(closed[0])
            raise ValueError(f'sidewall_angle {angle:g} deg closes the rounding of corner {corner + 1} (radius '
                             f'{radii[corner]:g} m) before z1, where the outline has moved by {abs(top_offset):g} m: '
                             'its radius must be larger than that; raise it, or lower the angle or the height')
    if kind_name in POLYGON_KINDS:
        _check_polygon_taper(values['points'], top_offset)


def _offset_corners(values, offset) -> tuple:
    """(corner points (n, 2), radii) of a rounded polygon offset inward by `offset` [m]: the radius of a corner that
    points outward shrinks by it, that of an inside corner grows, a sharp corner stays sharp."""
    corners, radii = np.asarray(values['corner_points'], dtype=np.float64), np.asarray(values['corner_radii'])
    turning = _corner_geometry(corners, radii)[3]
    outward = np.sign(turning) * math.copysign(1.0, float(np.sum(turning)))   # a simple polygon turns by +-2 pi in all
    return corners + offset * _inward_mitres(corners), np.where(radii > 0.0, radii - offset * outward, 0.0)


def _check_polygon_taper(points, top_offset):
    """ValueError when a polygon cannot be offset by up to top_offset [m] (mitred): it crosses itself, an edge
    vanishes or reverses, or the top section crosses itself (offsets are linear, so the top decides)."""
    vertices = np.asarray(points, dtype=np.float64)
    if _polygon_crosses_itself(vertices):
        raise ValueError('sidewall_angle needs a simple polygon (no crossing edges)')
    mitres = _inward_mitres(vertices)
    edges = np.roll(vertices, -1, axis=0) - vertices
    top_edges = edges + top_offset * (np.roll(mitres, -1, axis=0) - mitres)
    shrunk = np.flatnonzero(np.sum(top_edges * edges, axis=1) <= 0.0)
    if shrunk.size:
        raise ValueError(f'sidewall_angle collapses polygon edge {int(shrunk[0]) + 1} (vertex {int(shrunk[0]) + 1} '
                         f'to the next) before z1; lower the angle or the height')
    if _polygon_crosses_itself(vertices + top_offset * mitres):
        raise ValueError('sidewall_angle makes the polygon cross itself before z1; lower the angle or the height')


def _inward_mitres(vertices) -> np.ndarray:
    """(n, 2) float64 mitre vectors of a closed polygon's (n, 2) vertices: vertex i + d * mitre i offsets both adjacent
    edges inward by d [m] (orientation from the signed area); ValueError on a zero-length edge or a vertex turning
    back on itself."""
    edges = np.roll(vertices, -1, axis=0) - vertices    # edge i runs from vertex i to vertex i + 1
    lengths = np.hypot(edges[:, 0], edges[:, 1])
    if np.any(lengths <= 1e-9 * lengths.max()):
        raise ValueError(f'polygon vertex {int(np.argmin(lengths)) + 1} repeats the next one; remove it')
    signed_area = 0.5 * float(np.sum(vertices[:, 0] * np.roll(vertices[:, 1], -1)
                                     - np.roll(vertices[:, 0], -1) * vertices[:, 1]))
    normals = np.sign(signed_area) * np.column_stack([-edges[:, 1], edges[:, 0]]) / lengths[:, None]
    previous = np.roll(normals, 1, axis=0)                # edge i - 1 ends at vertex i
    denominators = 1.0 + np.sum(previous * normals, axis=1)
    if np.any(denominators < 1e-9):
        raise ValueError(f'polygon turns back on itself at vertex {int(np.argmin(denominators)) + 1}')
    return (previous + normals) / denominators[:, None]


_CROSSING_BLOCK = 256   # edges tested at once, against the edges whose boxes reach theirs (memory of long outlines)


def _polygon_crosses_itself(vertices) -> bool:
    """True when two non-adjacent edges of the closed polygon (n, 2) cross (strictly; vectorised over edge pairs, in
    blocks of consecutive edges for polygons of many vertices)."""
    n_vertices = len(vertices)
    if n_vertices < 4:
        return False
    starts, ends = vertices, np.roll(vertices, -1, axis=0)

    def side(origin, tip, point):   # sign of cross(tip - origin, point - origin), broadcast
        return ((tip[..., 0] - origin[..., 0]) * (point[..., 1] - origin[..., 1])
                - (tip[..., 1] - origin[..., 1]) * (point[..., 0] - origin[..., 0]))

    index = np.arange(n_vertices)
    blocked = n_vertices > _CROSSING_BLOCK
    if blocked:
        lower, upper = np.minimum(starts, ends), np.maximum(starts, ends)
    for first in range(0, n_vertices, _CROSSING_BLOCK):
        block, others = index[first:first + _CROSSING_BLOCK], index
        if blocked:   # edges that cross have overlapping boxes
            others = np.flatnonzero(np.all((lower <= upper[block].max(axis=0)) & (upper >= lower[block].min(axis=0)),
                                           axis=1))
        start_a, end_a = starts[block][:, None], ends[block][:, None]
        start_b, end_b = starts[others][None, :], ends[others][None, :]
        crossing = ((side(start_a, end_a, start_b) * side(start_a, end_a, end_b) < 0.0)
                    & (side(start_b, end_b, start_a) * side(start_b, end_b, end_a) < 0.0))
        gap = (others[None, :] - block[:, None]) % n_vertices
        if np.any(crossing & (gap > 1) & (gap < n_vertices - 1)):
            return True
    return False


def _points_on_one_line(points) -> bool:
    """True when every vertex lies on the line from the first to the farthest vertex (relative 1e-9), so the polygon
    has zero area; a shoelace test would also reject even-odd bow ties, whose signed area cancels."""
    origin_x, origin_y = points[0]
    offsets = [(point_x - origin_x, point_y - origin_y) for point_x, point_y in points[1:]]
    far_x, far_y = max(offsets, key=lambda offset: offset[0] ** 2 + offset[1] ** 2)
    far_squared = far_x ** 2 + far_y ** 2
    return all(abs(far_x * offset_y - far_y * offset_x) <= 1e-9 * far_squared for offset_x, offset_y in offsets)


def resolve_geometry(spec, parameters, errors=None, masks=False) -> dict:
    """Evaluate every geometry object -> {name: ResolvedShape} in spec order; ValueError naming the first failure.
    errors=dict -> partial mode: record {name: message}, skip the object and its dependents, never raise. A printed
    object comes back as a union of its polygons, an array of varying copies as a union of its copies; the mask shapes
    under a printed one are no part of the device (meshers read every shape of the dict), so they are left out unless
    masks (drawing them). The parts of composites that the spec selects follow at the end (_part_shape)."""
    failures, objects = {}, {}
    for obj in spec.geometry:
        if obj.name in objects:
            failures[obj.name] = 'duplicate geometry name'
        objects[obj.name] = obj
    members = varied_members(spec)   # evaluated by their array, once per copy
    single = [obj for obj in objects.values() if obj.name not in failures and obj.name not in members]
    shapes, copies = _resolve_objects(single, objects, parameters, spec.source_folder, failures)
    if failures:
        if errors is None:
            first = next(obj.name for obj in spec.geometry if obj.name in failures)
            raise ValueError(f'geometry {first!r}: {failures[first]}')
        errors.update(failures)
    hidden = set() if masks else mask_objects(spec)
    ordered = {}   # spec order, each array's copies right after it (the meshers read every primitive in this order)
    for obj in spec.geometry:
        if obj.name in shapes and obj.name not in hidden:
            ordered[obj.name] = shapes[obj.name]
            ordered.update(copies.get(obj.name, {}))
    ordered.update(resolve_parts(spec, ordered))
    return ordered


def _resolve_objects(single, objects, parameters, folder, failures) -> tuple:
    """(shapes, copies) of the GeometrySpecs `single` of a model with objects {name: GeometrySpec}: shapes = {name:
    ResolvedShape} of them and, for lookups, of the copies {array name: {copy name: ResolvedShape}}. What fails goes
    into failures {name: message}, its dependents too."""
    evaluated = {}            # name -> (kind name, values) for objects whose own params resolved
    shapes, pending, copies = {}, {}, {}

    for obj in single:
        try:
            if obj.kind == VARIED_KIND and isinstance(obj.params, dict):
                base = obj.params.get('base')
                if isinstance(base, str) and base and base not in objects:
                    raise ValueError(f'unknown input object {base!r}; domain objects: {_domain_names(objects, obj.name)}')
                values, own, inner = _varied_copies(obj, objects, parameters, folder, failures)
                shapes.update(own)
                copies.update(inner)
                for group in inner.values():
                    shapes.update(group)
                shapes[obj.name] = ResolvedShape(obj.name, 'union', values)
            else:
                evaluated[obj.name] = (obj.kind, _resolve_object_values(obj, parameters, folder))
        except (ValueError, KeyError, TypeError) as exc:
            failures[obj.name] = error_message(exc)

    for name, (kind_name, values) in evaluated.items():
        kind = GEOMETRY_KINDS[kind_name]
        if not kind.composite:
            shapes[name] = ResolvedShape(name, kind_name, values)
            continue
        inputs = composite_inputs(kind, values)
        unknown = next((item for item in inputs if item not in objects), None)
        if unknown is not None:
            failures[name] = f'unknown input object {unknown!r}; domain objects: {_domain_names(objects, name)}'
        else:
            pending[name] = inputs

    progress = True
    while pending and progress:
        progress = False
        for name, inputs in list(pending.items()):
            failed_input = next((item for item in inputs if item in failures), None)
            if failed_input is not None:
                failures[name] = f'input object {failed_input!r} failed'
            elif all(item in shapes for item in inputs):
                problem = _input_problem(inputs, shapes)
                if problem is not None:
                    failures[name] = problem + (_domain_names(objects, name) if problem.endswith(': ') else '')
                else:
                    kind_name, values = evaluated[name]
                    if kind_name == 'array':   # copies join shapes for lookups (an outer array copies them)
                        copies[name] = _array_copies(name, values, shapes)
                        shapes.update(copies[name])
                    elif kind_name == PRINTED_KIND:
                        from .lithography import printed_shapes
                        try:
                            copies[name] = printed_shapes(name, values, shapes)
                        except ValueError as exc:
                            failures[name] = error_message(exc)
                            del pending[name]
                            progress = True
                            continue
                        shapes.update(copies[name])
                        kind_name = 'union'
                    shapes[name] = ResolvedShape(name, kind_name, values)
            else:
                continue
            del pending[name]
            progress = True
    for name in pending:
        failures[name] = f'composite inputs form a cycle among {sorted(pending)}'
    return shapes, copies


def _domain_names(objects, name) -> str:
    """The domain objects besides `name`, for a message."""
    return ', '.join(str(other.name) for other in objects.values() if other.name != name and other.kind in GEOMETRY_KINDS
                     and GEOMETRY_KINDS[other.kind].entity_kind == 'domain') or 'none'


def _input_problem(inputs, shapes):
    """Why the resolved inputs cannot be combined (an ending ': ' asks for the list of domain objects), else None."""
    imported = next((item for item in inputs if shapes[item].kind == CAD_KIND), None)
    if imported is not None:
        return (f'input {imported!r} is a cad_solid: imported solids take their elements from the gmsh fragments and '
                'cannot be combined; use them as objects of their own')
    wrong = next((item for item in inputs if GEOMETRY_KINDS[shapes[item].kind].entity_kind != 'domain'), None)
    if wrong is not None:
        return f'input {wrong!r} is a {shapes[wrong].kind}, not a domain object; domain objects: '
    return None


def resolve_parts(spec, shapes, names=None) -> dict:
    """{'<composite>.<part>': ResolvedShape} of the selected_parts whose composite is resolved in shapes."""
    return {name: _part_shape(name, chain, shapes) for name, chain in selected_parts(spec, names).items()
            if chain[0] in shapes}


# ---- rasterisation ----
def _shape(name, resolved) -> ResolvedShape:
    """resolved[name]; KeyError naming the object when it is unknown or failed to resolve."""
    shape = resolved.get(name)
    if shape is None:
        raise KeyError(f'geometry object {name!r} is not resolved (unknown or failed); resolved: {list(resolved)}')
    return shape


def _domain_shape(name, resolved) -> ResolvedShape:
    """_shape of a domain object to rasterize; ValueError for a point / line object."""
    shape = _shape(name, resolved)
    if GEOMETRY_KINDS[shape.kind].entity_kind != 'domain':
        raise ValueError(f'rasterize: {name!r} is a {shape.kind} object; only domain objects rasterize')
    return shape


# Polygon tests: up to _LOOPED_EDGES edges, one array operation per edge over all points is fastest. Above, the points
# are sorted by y, so an edge meets a contiguous run of them, and the short runs of many edges are tested in one call.
_LOOPED_EDGES = 32
_SORTED_POINTS = 1 << 20   # points sorted at once (memory of large mapped windows)
_PAIRED_EDGES = 2048       # edges whose (edge, row) pairs are listed in one call ...
_PAIRED_ROWS = 512         # ... up to this many rows per edge on average: longer runs are cheaper edge by edge
_CELLS_PER_EDGE = 4000     # grids with more cells per edge toggle whole blocks edge by edge,
_COUNTED_CELLS = 1 << 22   # as do larger grids and outlines with more (edge, row) pairs (memory of the counts)


def _polygon_mask(points, X, Y, xp):
    """Even-odd point-in-polygon test of the coordinates (X, Y); the polygon is implicitly closed. Computed in the
    dtype of the coordinates, bit-identical for every number of edges."""
    if len(points) > _LOOPED_EDGES:
        x_flat, y_flat = X.ravel(), xp.broadcast_to(Y, X.shape).ravel()
        parts = [_sorted_polygon_mask(points, x_flat[first:first + _SORTED_POINTS],
                                      y_flat[first:first + _SORTED_POINTS], xp)
                 for first in range(0, len(x_flat), _SORTED_POINTS)]
        return xp.concatenate(parts).reshape(X.shape) if parts else xp.zeros(X.shape, dtype=bool)
    inside = xp.zeros(X.shape, dtype=bool)
    n_points = len(points)
    for index in range(n_points):
        xa, ya = points[index]
        xb, yb = points[(index + 1) % n_points]
        if ya == yb:
            continue              # horizontal edges never toggle a crossing
        straddles = (Y < ya) != (Y < yb)
        x_crossing = xa + (Y - ya) * ((xb - xa) / (yb - ya))
        inside ^= straddles & (X < x_crossing)
    return inside


def _straddling_edges(points, dtype, rows_below) -> tuple:
    """Host arrays (xa, ya, slope dx / dy, first row, row count) of the polygon's edges that straddle at least one of
    the ascending rows, the floats in dtype; rows_below(values): the number of rows < each value."""
    starts = np.asarray(points, dtype=np.float64)
    below = rows_below(starts[:, 1].astype(dtype))
    below_next = np.roll(below, -1)
    edges = np.flatnonzero(below != below_next)
    x_start, y_start = starts[edges].T
    x_end, y_end = starts[(edges + 1) % len(starts)].T
    slopes = (x_end - x_start) / (y_end - y_start)
    return (x_start.astype(dtype), y_start.astype(dtype), slopes.astype(dtype),
            np.minimum(below, below_next)[edges], np.abs(below_next - below)[edges])


def _edge_row_pairs(first_rows, row_counts) -> tuple:
    """(edge index, row index) of every pair of an edge and a row it straddles."""
    stops = np.cumsum(row_counts)
    rows = np.arange(row_counts.sum()) + np.repeat(first_rows - (stops - row_counts), row_counts)
    return np.repeat(np.arange(len(row_counts)), row_counts), rows


def _sorted_polygon_mask(points, x, y, xp):
    """_polygon_mask of 1D coordinates by points sorted along y."""
    order = xp.argsort(y)
    x_sorted, y_sorted = x[order], y[order]
    xa, ya, slopes, first_rows, row_counts = _straddling_edges(
        points, y.dtype, lambda values: to_host(xp.searchsorted(y_sorted, xp.asarray(values), side='left')))
    toggled = xp.zeros(len(x), dtype=bool)
    for start in range(0, len(xa), _PAIRED_EDGES):
        block = slice(start, start + _PAIRED_EDGES)
        first_block, count_block = first_rows[block], row_counts[block]
        if count_block.sum() > _PAIRED_ROWS * len(count_block):
            for edge, first, count in zip(range(start, len(xa)), first_block.tolist(), count_block.tolist()):
                run = slice(first, first + count)
                toggled[run] ^= x_sorted[run] < xa[edge] + (y_sorted[run] - ya[edge]) * slopes[edge]
            continue
        edge_of, rows = (xp.asarray(pairs) for pairs in _edge_row_pairs(first_block, count_block))
        x_crossing = (xp.asarray(xa[block])[edge_of]
                      + (y_sorted[rows] - xp.asarray(ya[block])[edge_of]) * xp.asarray(slopes[block])[edge_of])
        toggles = xp.bincount(rows[x_sorted[rows] < x_crossing], minlength=len(x))
        toggled ^= (toggles & 1).astype(bool)
    inside = xp.empty(len(x), dtype=bool)
    inside[order] = toggled
    return inside


def _polygon_mask_grid(points, x_column, y_row, xp):
    """_polygon_mask on the grid x_column (1D xp, non-decreasing) x y_row (1D non-decreasing numpy): each edge XORs
    only the y columns it straddles, found by searchsorted in the dtype of y_row, so the result is bit-identical."""
    n_points, n_cells = len(points), len(x_column) * len(y_row)
    if n_points > max(_LOOPED_EDGES, n_cells // _CELLS_PER_EDGE) and 0 < n_cells <= _COUNTED_CELLS:
        edges = _straddling_edges(points, y_row.dtype, lambda values: np.searchsorted(y_row, values, side='left'))
        if edges[-1].sum() <= _COUNTED_CELLS:
            return _counted_mask_grid(edges, x_column, y_row, xp)
    inside = xp.zeros((len(x_column), len(y_row)), dtype=bool)
    y_device = xp.asarray(y_row)
    x_device = x_column[:, None]
    for index in range(n_points):
        xa, ya = points[index]
        xb, yb = points[(index + 1) % n_points]
        if ya == yb:
            continue              # horizontal edges never toggle a crossing
        # y_row < v holds exactly for indices below searchsorted(y_row, v, 'left'), so the straddled range is:
        row_a, row_b = np.searchsorted(y_row, np.array((ya, yb), dtype=y_row.dtype), side='left')
        row_start, row_stop = int(min(row_a, row_b)), int(max(row_a, row_b))
        if row_start == row_stop:
            continue
        x_crossing = xa + (y_device[row_start:row_stop] - ya) * ((xb - xa) / (yb - ya))
        inside[:, row_start:row_stop] ^= x_device < x_crossing[None, :]
    return inside


def _counted_mask_grid(edges, x_column, y_row, xp):
    """_polygon_mask_grid from the crossings of all edges (_straddling_edges) at once: a cell is inside when an odd
    number of the crossings of its row lie beyond it."""
    xa, ya, slopes, first_rows, row_counts = edges
    n_x, n_y = len(x_column), len(y_row)
    edge_of, rows = _edge_row_pairs(first_rows, row_counts)
    x_crossing = xa[edge_of] + (y_row[rows] - ya[edge_of]) * slopes[edge_of]
    cells_before = xp.searchsorted(x_column, xp.asarray(x_crossing), side='left')
    crossings = xp.bincount(cells_before * n_y + xp.asarray(rows), minlength=(n_x + 1) * n_y).reshape(n_x + 1, n_y)
    # modulo 256 keeps the parity
    beyond = xp.cumsum(crossings[:0:-1].astype(np.uint8), axis=0, dtype=np.uint8)[::-1]
    return (beyond & 1).astype(bool)


def rasterize(name, resolved, X, Y, xp):
    """Bool mask (shape of X) of cell centres (X, Y) inside domain object name (3D: its xy footprint); composites
    recurse. Rectangles (and polygons) are half-open [x0, x1) x [y0, y1) like Domain.rect_mask; circles/ellipses
    closed."""
    shape = _domain_shape(name, resolved)
    values = shape.values
    kind = shape.kind
    if not is_plain(shape):
        footprint = _footprint(shape)
        return rasterize(footprint.name, {footprint.name: footprint}, X, Y, xp)
    if kind in _BOX_LIKE_KINDS:
        return (X >= values['x0']) & (X < values['x1']) & (Y >= values['y0']) & (Y < values['y1'])
    if kind == 'rounded_rectangle':
        return _rounded_inside(values, 0.0, X, Y, xp)
    if kind in ('circle', 'cylinder_z', 'sphere'):   # a sphere's 2D footprint: its equator disc
        return (X - values['cx']) ** 2 + (Y - values['cy']) ** 2 <= values['r'] ** 2
    if kind == 'ellipse':
        angle = math.radians(values['angle'])
        cos_angle, sin_angle = math.cos(angle), math.sin(angle)
        offset_x = X - values['cx']
        offset_y = Y - values['cy']
        local_u = (offset_x * cos_angle + offset_y * sin_angle) / values['a']
        local_v = (offset_y * cos_angle - offset_x * sin_angle) / values['b']
        return local_u ** 2 + local_v ** 2 <= 1.0
    if kind in POLYGON_KINDS:
        return _polygon_mask(values['points'], X, Y, xp)
    if kind == 'array' and len(values['inputs']) >= _BUCKETED_COPIES:
        mask = _array_mask(shape, resolved, X, Y, xp)
        if mask is not None:
            return mask
    if kind == 'union' and len(values['inputs']) >= _BUCKETED_COPIES:
        X, Y = xp.broadcast_arrays(X, Y)
        return _union_points(values['inputs'], resolved, (X.reshape(-1), Y.reshape(-1)),
                             lambda item, at: rasterize(item, resolved, at[0], at[1], xp), xp).reshape(X.shape)
    if kind in UNION_KINDS + ('intersection',):
        inputs = values['inputs']
        mask = rasterize(inputs[0], resolved, X, Y, xp)
        for other in inputs[1:]:
            if kind in UNION_KINDS:
                mask |= rasterize(other, resolved, X, Y, xp)
            else:
                mask &= rasterize(other, resolved, X, Y, xp)
        return mask
    if kind == 'difference':
        mask = rasterize(values['base'], resolved, X, Y, xp)
        for other in values['subtract']:
            mask &= ~rasterize(other, resolved, X, Y, xp)
        return mask
    raise ValueError(f'rasterize: unsupported geometry kind {kind!r}')


def _rounded_inside(values, offset, u, v, xp):
    """Points (u, v) inside a rounded_rectangle offset inward by `offset` [m] (a number or per point; corner radius
    max(r - offset, 0)): half-open along the straight sides like rectangles, closed on the corner arcs like circles."""
    x0, y0 = values['x0'] + offset, values['y0'] + offset
    x1, y1 = values['x1'] - offset, values['y1'] - offset
    if isinstance(offset, (int, float)):   # Python floats keep float32 centres float32
        radius = max(values['r'] - offset, 0.0)
    else:
        radius = xp.maximum(values['r'] - offset, 0.0)
    beyond_x = xp.maximum(xp.maximum(x0 + radius - u, u - (x1 - radius)), 0.0)
    beyond_y = xp.maximum(xp.maximum(y0 + radius - v, v - (y1 - radius)), 0.0)
    return (u >= x0) & (u < x1) & (v >= y0) & (v < y1) & (beyond_x ** 2 + beyond_y ** 2 <= radius ** 2)


def _array_mask(shape, resolved, X, Y, xp):
    """rasterize of an array by _array_points (None when the plain union over its copies is cheaper)."""
    X, Y = xp.broadcast_arrays(X, Y)
    inside = _array_points(shape, resolved, (X.reshape(-1), Y.reshape(-1)),
                           lambda copy, at: rasterize(copy, resolved, at[0], at[1], xp), xp)
    return None if inside is None else inside.reshape(X.shape)


def _array_points(shape, resolved, coordinates, test, xp):
    """Bool per point of an array without a full test per copy (None when its copies overlap so far that the plain
    union is cheaper): coordinates = flat (x, y) or (x, y, z) arrays; per point the copies whose bounding box can hold
    it, by the pitch arithmetic on the base box (z only for 3D points of a z-bounded base, else every layer), each
    copy tested only at its points by test(copy name, coordinates there), so it equals the union of the copies."""
    values = shape.values
    copies = values['inputs']
    counts = (values['nx'], values['ny'], values['nz'])
    pitches = (values['pitch_x'], values['pitch_y'], values.get('pitch_z') or 0.0)
    x0, y0, x1, y1 = bounding_box(copies[0], resolved)
    spans = [(x0, x1), (y0, y1)]
    if len(coordinates) == 3 and counts[2] > 1:
        z_lo, z_hi = z_extent(copies[0], resolved)
        if math.isfinite(z_lo) and math.isfinite(z_hi):
            spans.append((z_lo, z_hi))
    axes, passes = [], 1
    for (lo, hi), pitch, count in zip(spans, pitches, counts):
        margin = 1e-6 * (abs(lo) + abs(hi) + count * pitch)   # >> float32 rounding of the centres
        reach = int(math.floor((hi - lo + 2.0 * margin) / pitch)) + 2
        axes.append((lo, hi, pitch, count, margin, reach))
        passes *= reach
    if passes >= len(copies):
        return None
    candidates = [_copy_candidates(coordinate, *axis, xp) for coordinate, axis in zip(coordinates, axes)]
    strides = (1, counts[0], counts[0] * counts[1])
    layers = range(1, 1 if len(axes) == 3 else counts[2])   # z not bucketed: the copies above share the candidates
    inside = xp.zeros(coordinates[0].shape, dtype=bool)
    for combination in itertools.product(*candidates):
        valid = ~inside
        for _, axis_valid in combination:
            valid &= axis_valid
        hit = xp.flatnonzero(valid)
        if hit.size == 0:
            continue
        cell = sum(index[hit] * stride for (index, _), stride in zip(combination, strides))
        order = xp.argsort(cell)
        hit, cell = hit[order], cell[order]
        starts = xp.flatnonzero(xp.concatenate((xp.ones(1, dtype=bool), cell[1:] != cell[:-1])))
        bounds = starts.tolist() + [int(hit.size)]
        for start, stop, first_copy in zip(bounds[:-1], bounds[1:], cell[starts].tolist()):
            points = hit[start:stop]
            at = [coordinate[points] for coordinate in coordinates]
            found = test(copies[first_copy], at)
            for layer_index in layers:
                found = found | test(copies[first_copy + layer_index * strides[2]], at)
            inside[points] = found
    return inside


def _union_points(inputs, resolved, coordinates, test, xp):
    """Bool per point (flat x, y[, z] arrays) of a union of many inputs: with the points sorted along x each input is
    tested only at those its bounding box can hold, by test(input name, coordinates there): the union of the inputs."""
    boxes = np.array([bounding_box(item, resolved) for item in inputs], dtype=np.float64)
    margin = 1e-6 * (np.abs(boxes[:, :2]) + np.abs(boxes[:, 2:]))   # >> float32 rounding of the centres
    low, high = boxes[:, :2] - margin, boxes[:, 2:] + margin
    x, y = (coordinate.astype(xp.float64) for coordinate in coordinates[:2])
    order = xp.argsort(x)
    x, y = x[order], y[order]
    first = to_host(xp.searchsorted(x, xp.asarray(low[:, 0]), side='left')).tolist()
    stop = to_host(xp.searchsorted(x, xp.asarray(high[:, 0]), side='right')).tolist()
    inside = xp.zeros(x.shape, dtype=bool)
    for item, start, end, y_lo, y_hi in zip(inputs, first, stop, low[:, 1].tolist(), high[:, 1].tolist()):
        if end <= start:
            continue
        near = y[start:end]
        points = order[start + xp.flatnonzero((near >= y_lo) & (near <= y_hi))]
        if points.size:
            inside[points] |= test(item, [coordinate[points] for coordinate in coordinates])
    return inside


def _copy_candidates(coordinate, lo, hi, pitch, count, margin, reach, xp) -> list:
    """[(int64 copy index, bool valid)] per candidate step along one axis: the copies c (0 <= c < count) whose interval
    [lo, hi] + c pitch, widened by margin, holds each point's coordinate (float64 arithmetic)."""
    coordinate = coordinate.astype(xp.float64)
    first = xp.ceil((coordinate - (hi + margin)) / pitch)
    candidates = []
    for step in range(reach):
        index = first + step
        valid = ((index >= 0) & (index < count) & (coordinate >= (lo - margin) + index * pitch)
                 & (coordinate <= (hi + margin) + index * pitch))
        candidates.append((xp.clip(xp.nan_to_num(index), 0, count - 1).astype(xp.int64), valid))
    return candidates


def _box_reaches(name, resolved, x_centres, y_centres) -> bool:
    """False when the bounding box of `name` holds no centre of the 1D centres (rasterize_window gives it empty)."""
    x0, y0, x1, y1 = bounding_box(name, resolved)
    x_window, y_window = _centre_window(x_centres, x0, x1), _centre_window(y_centres, y0, y1)
    return x_window.stop > x_window.start and y_window.stop > y_window.start


def _array_inputs_near(values, resolved, x_centres, y_centres) -> list:
    """The copies of an array whose box (the base box moved by the pitches, copies i fastest) can reach the centres;
    an upper bound of the copies rasterize_window finds non-empty there (every input for a non-positive pitch)."""
    copies = values['inputs']
    counts = (values['nx'], values['ny'], values['nz'])
    if len(copies) < _BUCKETED_COPIES or x_centres.size == 0 or y_centres.size == 0:
        return copies
    x0, y0, x1, y1 = bounding_box(copies[0], resolved)
    ranges = []
    for lo, hi, centres, pitch, count in ((x0, x1, x_centres, values['pitch_x'], counts[0]),
                                          (y0, y1, y_centres, values['pitch_y'], counts[1])):
        if count == 1:
            ranges.append(range(1))
            continue
        if not pitch > 0.0:
            return copies
        first_centre, last_centre = float(centres[0]), float(centres[-1])
        # >= the _centre_window margin of every copy box, plus the rounding of index * pitch
        margin = 1e-6 * (abs(lo) + abs(hi) + abs(first_centre) + abs(last_centre) + 2.0 * count * pitch)
        first = max(0, math.ceil((first_centre - margin - hi) / pitch))
        last = min(count - 1, math.floor((last_centre + margin - lo) / pitch))
        ranges.append(range(first, last + 1))
    return [copies[i + counts[0] * (j + counts[1] * k)] for k in range(counts[2]) for j in ranges[1]
            for i in ranges[0]]


def _centre_window(centres, lo, hi) -> slice:
    """Slice of the non-decreasing 1D centres within [lo, hi], widened by ~16 float32 ulps of the bounds so every
    centre a rounded inside test can accept stays in."""
    margin = 1e-6 * (abs(lo) + abs(hi))
    start = int(np.searchsorted(centres, lo - margin, side='left'))
    stop = int(np.searchsorted(centres, hi + margin, side='right'))
    return slice(start, max(start, stop))


def _intersect_windows(window_a, window_b) -> tuple:
    """Overlap of two (slice x, slice y) windows (possibly empty)."""
    overlap = []
    for slice_a, slice_b in zip(window_a, window_b):
        start = max(slice_a.start, slice_b.start)
        overlap.append(slice(start, max(start, min(slice_a.stop, slice_b.stop))))
    return tuple(overlap)


def _relative_window(window, outer) -> tuple:
    """window (inside outer) as slices into an array cropped to outer."""
    return tuple(slice(inner.start - box.start, inner.stop - box.start) for inner, box in zip(window, outer))


def _window_shape(window) -> tuple:
    return tuple(axis.stop - axis.start for axis in window)


def rasterize_window(name, resolved, x_centres, y_centres, xp, z=None) -> tuple:
    """((slice x, slice y), fresh bool mask cropped to it) of domain object name on the outer grid of the
    non-decreasing 1D numpy centres; each primitive is tested only on its bounding-box sub-window (as rasterize).
    z (3D: a float32 cell-centre height) gives the cross-section at that height (None: the xy footprint); empty
    window when it misses."""
    shape = _domain_shape(name, resolved)
    values = shape.values
    kind = shape.kind
    if not GEOMETRY_KINDS[kind].composite:
        parts = _section(shape, z)[1] if z is not None else [shape if is_plain(shape) else _footprint(shape)]
        if not (len(parts) == 1 and parts[0] is shape):   # sphere slab circle, taper offset, x / y extrusion boxes
            return _rasterize_parts(name, parts, x_centres, y_centres, xp)
    if kind in UNION_KINDS + ('intersection',):
        inputs = values['inputs']
        if kind == 'array':
            inputs = _array_inputs_near(values, resolved, x_centres, y_centres)
        elif kind == 'union':   # an input whose box misses the centres rasterizes empty: skip its recursion
            inputs = [item for item in inputs if _box_reaches(item, resolved, x_centres, y_centres)]
        parts = [rasterize_window(item, resolved, x_centres, y_centres, xp, z) for item in inputs]
        if kind in UNION_KINDS:
            parts = [part for part in parts if 0 not in part[1].shape]   # an empty part must not widen the window
            if not parts:
                return _EMPTY_WINDOW, xp.zeros((0, 0), dtype=bool)
            window = tuple(slice(min(part_window[axis].start for part_window, _ in parts),
                                 max(part_window[axis].stop for part_window, _ in parts)) for axis in (0, 1))
            mask = xp.zeros(_window_shape(window), dtype=bool)
            for part_window, part_mask in parts:
                mask[_relative_window(part_window, window)] |= part_mask
            return window, mask
        window = parts[0][0]
        for part_window, _ in parts[1:]:
            window = _intersect_windows(window, part_window)
        mask = xp.ones(_window_shape(window), dtype=bool)
        if 0 not in mask.shape:
            for part_window, part_mask in parts:
                mask &= part_mask[_relative_window(window, part_window)]
        return window, mask
    if kind == 'difference':
        window, mask = rasterize_window(values['base'], resolved, x_centres, y_centres, xp, z)
        for other in values['subtract']:
            if 0 in mask.shape or not _box_reaches(other, resolved, x_centres[window[0]], y_centres[window[1]]):
                continue
            other_window, other_mask = rasterize_window(other, resolved, x_centres, y_centres, xp, z)
            overlap = _intersect_windows(window, other_window)
            if 0 not in _window_shape(overlap):
                mask[_relative_window(overlap, window)] &= ~other_mask[_relative_window(overlap, other_window)]
        return window, mask
    x0, y0, x1, y1 = bounding_box(name, resolved)
    window = (_centre_window(x_centres, x0, x1), _centre_window(y_centres, y0, y1))
    window_shape = _window_shape(window)
    x_window = xp.asarray(x_centres[window[0]])
    if kind in POLYGON_KINDS:
        return window, _polygon_mask_grid(values['points'], x_window, y_centres[window[1]], xp)
    y_window = xp.asarray(y_centres[window[1]])
    if kind in _SEPARABLE_KINDS:   # (n, 1) x (1, m) operands: the float temporaries of one axis stay 1D
        return window, rasterize(name, resolved, x_window[:, None], y_window[None, :], xp)
    X = xp.broadcast_to(x_window[:, None], window_shape)
    Y = xp.broadcast_to(y_window[None, :], window_shape)
    return window, rasterize(name, resolved, X, Y, xp)


def rasterize_mapped(name, resolved, x_mapped, y_mapped, xp, z=None) -> tuple:
    """rasterize_window on a polar / spherical window: ((slice x, slice y) of the selected cells' index box, fresh
    bool mask cropped to it) from the 2D drawing-plane cell centres x_mapped, y_mapped (DomainMap.to_physical); z (a
    cylindrical sector, float32 cell-centre height): the cross-section there, None the xy footprint."""
    mask = _mapped_section_mask(name, resolved, x_mapped, y_mapped, xp, z)
    window = _occupied_window(mask, xp)
    if window is None:
        return _EMPTY_WINDOW, xp.zeros((0, 0), dtype=bool)
    return window, xp.ascontiguousarray(mask[window])


def rasterize_mapped_box(name, resolved, x_mapped, y_mapped, z_centres, xp) -> tuple:
    """rasterize_box on a cylindrical (r, phi, z) sector: ((slice x, slice y, slice z), fresh bool mask cropped to it)
    from the 2D drawing-plane centres x_mapped, y_mapped and the 1D numpy float32 z centres, one full-plane raster
    per distinct cross-section."""
    z_lo, z_hi = z_extent(name, resolved)
    window_z = _centre_window(z_centres, max(z_lo, float(z_centres[0])), min(z_hi, float(z_centres[-1])))
    sections, layer_keys = {}, []
    for k in range(window_z.start, window_z.stop):
        key = cross_section_key(name, resolved, z_centres[k])
        if key not in sections:
            sections[key] = _mapped_section_mask(name, resolved, x_mapped, y_mapped, xp, z_centres[k])
        layer_keys.append(key)
    footprint = None
    for section in sections.values():
        footprint = section.copy() if footprint is None else footprint | section
    window_xy = None if footprint is None else _occupied_window(footprint, xp)
    if window_xy is None:
        return _EMPTY_WINDOW + (slice(0, 0),), xp.zeros((0, 0, 0), dtype=bool)
    mask = xp.empty(_window_shape(window_xy) + (len(layer_keys),), dtype=bool)
    for offset, key in enumerate(layer_keys):
        mask[:, :, offset] = sections[key][window_xy]
    return window_xy + (window_z,), mask


def _mapped_section_mask(name, resolved, x_mapped, y_mapped, xp, z=None):
    """Bool mask (shape of x_mapped) of the drawing-plane centres inside domain object name: its cross-section at
    height z (_section parts, composites recursive), None = the xy footprint (rasterize)."""
    if z is None:
        return rasterize(name, resolved, x_mapped, y_mapped, xp)
    shape = _domain_shape(name, resolved)
    if shape.kind == 'array' and len(shape.values['inputs']) >= _BUCKETED_COPIES:
        inside = _array_points(shape, resolved, (x_mapped.reshape(-1), y_mapped.reshape(-1)),
                               lambda copy, at: _mapped_section_mask(copy, resolved, *at, xp, z), xp)
        if inside is not None:
            return inside.reshape(x_mapped.shape)
    if shape.kind == 'union' and len(shape.values['inputs']) >= _BUCKETED_COPIES:
        return _union_points(shape.values['inputs'], resolved, (x_mapped.reshape(-1), y_mapped.reshape(-1)),
                             lambda item, at: _mapped_section_mask(item, resolved, *at, xp, z),
                             xp).reshape(x_mapped.shape)
    if shape.kind in UNION_KINDS + ('intersection',):
        masks = [_mapped_section_mask(item, resolved, x_mapped, y_mapped, xp, z)
                 for item in shape.values['inputs']]
        mask = masks[0]
        for other in masks[1:]:
            mask = (mask | other) if shape.kind in UNION_KINDS else (mask & other)
        return mask
    if shape.kind == 'difference':
        mask = _mapped_section_mask(shape.values['base'], resolved, x_mapped, y_mapped, xp, z)
        for other in shape.values['subtract']:
            mask = mask & ~_mapped_section_mask(other, resolved, x_mapped, y_mapped, xp, z)
        return mask
    mask = xp.zeros(x_mapped.shape, dtype=bool)
    for index, part in enumerate(_section(shape, z)[1]):
        part_name = f'{name}#{index}'
        mask |= rasterize(part_name, {part_name: ResolvedShape(part_name, part.kind, part.values)}, x_mapped, y_mapped,
                          xp)
    return mask


def _occupied_window(mask, xp):
    """(slice x, slice y) index box of the True cells of a 2D bool mask, None when it has none."""
    rows, columns = (xp.flatnonzero(mask.any(axis=axis)) for axis in (1, 0))
    if not rows.size:
        return None
    return (slice(int(rows[0]), int(rows[-1]) + 1), slice(int(columns[0]), int(columns[-1]) + 1))


def _rasterize_parts(name, parts, x_centres, y_centres, xp) -> tuple:
    """rasterize_window of the union of the plain shapes `parts` standing in for object name (empty for none)."""
    if not parts:
        return _EMPTY_WINDOW, xp.zeros((0, 0), dtype=bool)
    local = {f'{name}#{index}': ResolvedShape(f'{name}#{index}', part.kind, part.values)
             for index, part in enumerate(parts)}
    if len(parts) == 1:
        return rasterize_window(next(iter(local)), local, x_centres, y_centres, xp)
    union_name = f'{name}#union'
    local[union_name] = ResolvedShape(union_name, 'union', {'inputs': list(local)})
    return rasterize_window(union_name, local, x_centres, y_centres, xp)


def domain_object_boxes(spec, shapes, entity_lists, skip_all=False):
    """Yield (name, (x0, y0, x1, y1)) of the domain objects of each expanded entity list with a finite bounding box
    (a list that fails to expand is skipped: validate reports it; skip_all: lists holding 'all' too); the CPU
    estimates' rough interface counts."""
    for entities in entity_lists:
        try:
            names = expand_entities(spec, entities)
        except (ValueError, KeyError, TypeError):
            continue
        if skip_all and 'all' in names:
            continue
        for name in names:
            shape = shapes.get(name)
            if shape is None or GEOMETRY_KINDS[shape.kind].entity_kind != 'domain':
                continue
            box = bounding_box(name, shapes)
            if all(math.isfinite(value) for value in box):
                yield name, box


def bounding_box(name, resolved) -> tuple:
    """(x0, y0, x1, y1) enclosing the object (3D kinds: their xy footprint, z_extent gives z); an empty intersection
    collapses to a degenerate box."""
    shape = _shape(name, resolved)
    values = shape.values
    kind = shape.kind
    if not is_plain(shape):
        footprint = _footprint(shape)
        return bounding_box(footprint.name, {footprint.name: footprint})
    if kind in _BOX_LIKE_KINDS + ('rounded_rectangle',):
        return (values['x0'], values['y0'], values['x1'], values['y1'])
    if kind == SHEET_KIND:
        corners = _sheet_points(values)
        return (*corners[:, :2].min(axis=0).tolist(), *corners[:, :2].max(axis=0).tolist())
    if kind in ('circle', 'cylinder_z', 'sphere'):
        cx, cy, r = values['cx'], values['cy'], values['r']
        return (cx - r, cy - r, cx + r, cy + r)
    if kind == 'ellipse':
        angle = math.radians(values['angle'])
        a, b = values['a'], values['b']
        half_width = math.hypot(a * math.cos(angle), b * math.sin(angle))
        half_height = math.hypot(a * math.sin(angle), b * math.cos(angle))
        return (values['cx'] - half_width, values['cy'] - half_height,
                values['cx'] + half_width, values['cy'] + half_height)
    if kind in POLYGON_KINDS:
        xs = [px for px, _ in values['points']]
        ys = [py for _, py in values['points']]
        return (min(xs), min(ys), max(xs), max(ys))
    if kind == 'point':
        return (values['x'], values['y'], values['x'], values['y'])
    if kind == 'line':
        return (min(values['x0'], values['x1']), min(values['y0'], values['y1']),
                max(values['x0'], values['x1']), max(values['y0'], values['y1']))
    if kind in UNION_KINDS + ('intersection',):
        inputs = values['inputs']
        if kind == 'array':   # coordinates only grow with the copy index: the first and last copy bound them all
            inputs = [inputs[0], inputs[-1]]
        boxes = [bounding_box(item, resolved) for item in inputs]
        if kind in UNION_KINDS:
            return (min(box[0] for box in boxes), min(box[1] for box in boxes),
                    max(box[2] for box in boxes), max(box[3] for box in boxes))
        x0, y0 = max(box[0] for box in boxes), max(box[1] for box in boxes)
        x1, y1 = min(box[2] for box in boxes), min(box[3] for box in boxes)
        return (x0, y0, max(x0, x1), max(y0, y1))
    if kind == 'difference':
        return bounding_box(values['base'], resolved)
    raise ValueError(f'bounding_box: unsupported geometry kind {kind!r}')


def outline(name, resolved, n_segments=128, z=None) -> list:
    """Float64 (N, 2) polylines for drawing; closed shapes repeat the first vertex, composites give []. z (3D layer
    height): the cross-section there ([] when the object misses it; points / lines ignore z); None: the footprint."""
    shape = _shape(name, resolved)
    kind_info = GEOMETRY_KINDS[shape.kind]
    if kind_info.entity_kind == 'domain' and not kind_info.composite:
        parts = _section(shape, z)[1] if z is not None else [shape if is_plain(shape) else _footprint(shape)]
        if not (len(parts) == 1 and parts[0] is shape):
            return [polyline for part in parts for polyline in outline(part.name, {part.name: part}, n_segments)]
    values = shape.values
    kind = shape.kind
    if kind == SHEET_KIND:
        return _sheet_outline(values, z)
    if kind in _BOX_LIKE_KINDS:
        x0, y0, x1, y1 = values['x0'], values['y0'], values['x1'], values['y1']
        return [np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], dtype=np.float64)]
    if kind == 'rounded_rectangle':
        if not values['r'] > 0.0:
            return outline(name, {name: ResolvedShape(name, 'rectangle', values)}, n_segments)
        points = _rounded_outline_points(values, max(1, math.ceil(int(n_segments) / 4)))
        return [np.vstack([points, points[:1]])]
    if kind in ('circle', 'ellipse', 'cylinder_z', 'sphere'):
        theta = np.linspace(0.0, 2.0 * np.pi, int(n_segments) + 1)
        if kind != 'ellipse':
            semi_a = semi_b = values['r']
            angle = 0.0
        else:
            semi_a, semi_b, angle = values['a'], values['b'], math.radians(values['angle'])
        local_u = semi_a * np.cos(theta)
        local_v = semi_b * np.sin(theta)
        polyline = np.column_stack([values['cx'] + local_u * math.cos(angle) - local_v * math.sin(angle),
                                    values['cy'] + local_u * math.sin(angle) + local_v * math.cos(angle)])
        polyline[-1] = polyline[0]
        return [polyline]
    if kind in POLYGON_KINDS:
        vertices = np.array(values['points'], dtype=np.float64)
        if values.get('corner_points') and int(n_segments) * _ARC_STEP > 2.0 * math.pi:   # finer than its chords
            vertices = np.array(_sampled_pieces(rounded_polygon_pieces(values), 2.0 * math.pi / int(n_segments)))
        return [np.vstack([vertices, vertices[:1]])]
    if kind == 'point':
        return [np.array([[values['x'], values['y']]], dtype=np.float64)]
    if kind == 'line':
        return [np.array([[values['x0'], values['y0']], [values['x1'], values['y1']]], dtype=np.float64)]
    if GEOMETRY_KINDS[kind].composite:
        return []
    raise ValueError(f'outline: unsupported geometry kind {kind!r}')


# ---- 3D (spec v2): z intervals, cross-sections, box masks ----
_EMPTY_WINDOW = (slice(0, 0), slice(0, 0))


def _section(shape, z) -> tuple:
    """(key, parts) of a primitive at height z (float32 compare): parts = plain shapes whose union is its xy
    cross-section, key equal for heights with an identical one; (None, []) when z misses it. Plain prisms (half-open,
    None ends open): (True, [shape]); spheres (closed): (radius, [circle]); tapers: (offset, [offset shape]); x / y
    extrusions: (intervals, [one rectangle per interval where their plane shape crosses the height]), tapered:
    (height, [sampled polygons])."""
    values = shape.values
    if shape.kind == 'sphere':
        offset_z = float(np.float32(z)) - values['cz']
        if offset_z * offset_z > values['r'] ** 2:
            return None, []
        radius = math.sqrt(values['r'] ** 2 - offset_z * offset_z)
        return radius, [ResolvedShape(shape.name, 'circle', {'cx': values['cx'], 'cy': values['cy'], 'r': radius})]
    height = np.float32(z)
    if shape.kind in PRISM_KINDS and _axis(values) != 'z':
        return _extrusion_section(shape, float(height))
    z0, z1 = values.get('z0'), values.get('z1')
    if (z0 is not None and height < np.float32(z0)) or (z1 is not None and not height < np.float32(z1)):
        return None, []
    if is_plain(shape):
        return True, [shape]
    offset = (float(height) - z0) * _taper_tan(values)
    return offset, [_plane_shape(shape, offset)]


def _extrusion_section(shape, height) -> tuple:
    """_section of a prism extruded along x / y: its plane shape cut where its second coordinate (z) = height gives
    intervals of the first (y / x), each a rectangle between the extrusion's ends along x / y; a taper sweeps the
    offset shape's intervals along the axis into polygons (_swept_polygons)."""
    values = shape.values
    start, end = values['z0'], values['z1']
    tan_angle = _taper_tan(values)
    if tan_angle:
        offset_shape = _plane_offsetter(shape)
        polygons = _swept_polygons(np.linspace(start, end, _TAPER_LEVELS + 1), lambda level: _crossing_intervals(
            offset_shape((level - start) * tan_angle), 'y', height))
        return (height, [_model_polygon(shape.name, polygon, _axis(values)) for polygon in polygons]) if polygons \
            else (None, [])
    intervals = tuple(_crossing_intervals(_plane_shape(shape), 'y', height))
    if not intervals:
        return None, []
    boxes = [(start, lo, end, hi) if _axis(values) == 'x' else (lo, start, hi, end) for lo, hi in intervals]
    return intervals, [_rectangle(shape.name, box) for box in boxes]


_TAPER_LEVELS = 256   # steps along the axis of a sampled taper section (x / y extrusions, side views of z tapers)
_BISECTIONS = 48      # halvings locating where a swept section changes its number of intervals


def _taper_tan(values) -> float:
    """tan(sidewall_angle) of a prism's values (0 when absent)."""
    return math.tan(math.radians(values.get('sidewall_angle') or 0.0))


def _widest_offset(values) -> float:
    """Inward offset [m] of a prism's widest section: 0 (the shape as given) or, widening tapers, the far end's."""
    tan_angle = _taper_tan(values)
    return min(0.0, (values['z1'] - values['z0']) * tan_angle) if tan_angle else 0.0


def _plane_offsetter(shape):
    """offset -> _plane_shape(shape, offset), a tapered polygon's mitres computed once (untapered: offsets are 0)."""
    if shape.kind not in POLYGON_KINDS or not _taper_tan(shape.values):
        return lambda offset: _plane_shape(shape, offset)
    vertices = np.asarray(shape.values['points'], dtype=np.float64)
    mitres = _inward_mitres(vertices)
    plane_values = _plane_shape(shape).values
    return lambda offset: ResolvedShape(shape.name, 'polygon',
                                        dict(plane_values, points=(vertices + offset * mitres).tolist()))


def _crossing_intervals(shape, axis, position) -> list:
    """_line_intervals of non-zero length."""
    return [(lo, hi) for lo, hi in _line_intervals(shape, axis, position) if hi > lo]


def _swept_polygons(levels, intervals_at) -> list:
    """Closed float64 (N, 2) polylines in (value, level) of a region whose cut at each sorted level is the interval list
    intervals_at(level): one per interval of each run of levels with equally many, run ends bisected onto the change."""
    samples = []
    for level in (float(level) for level in levels):
        cut = intervals_at(level)
        while samples and len(cut) != len(samples[-1][1]):
            count, below, above = len(samples[-1][1]), samples[-1][0], level
            for _ in range(_BISECTIONS):
                middle = 0.5 * (below + above)
                if len(intervals_at(middle)) == count:
                    below = middle
                else:
                    above = middle
            if below > samples[-1][0]:
                samples.append((below, intervals_at(below)))
            if not above < level:
                break
            samples.append((above, intervals_at(above)))   # may differ from both neighbours: bisect again
        samples.append((level, cut))
    polylines, run = [], []
    for sample in samples + [None]:
        if sample is not None and run and len(sample[1]) == len(run[-1][1]):
            run.append(sample)
            continue
        if len(run) > 1:
            for index in range(len(run[0][1])):
                low_side = [(cut[index][0], level) for level, cut in run]               # upward
                high_side = [(cut[index][1], level) for level, cut in reversed(run)]    # downward
                polylines.append(np.array(low_side + high_side + low_side[:1], dtype=np.float64))
        run = [sample]
    return polylines


def _model_polygon(name, polyline, axis) -> ResolvedShape:
    """Plain xy polygon of a closed (value, level) polyline of a prism extruded along axis 'x' (level = x, value = y)
    or 'y' (value = x, level = y)."""
    points = polyline[:-1, ::-1] if axis == 'x' else polyline[:-1]
    return ResolvedShape(name, 'polygon', {'points': points.tolist()})


def _rectangle(name, box) -> ResolvedShape:
    """Plain rectangle ResolvedShape over box = (x0, y0, x1, y1), sorted."""
    return ResolvedShape(name, 'rectangle', dict(zip(('x0', 'y0', 'x1', 'y1'), box)))


def _plane_shape(shape, offset=0.0) -> ResolvedShape:
    """A prism's 2D shape as a plain prism with open ends in its own plane coordinates, offset inward by `offset` [m]
    (negative: outward): rectangles on every side, the circle radius, both ellipse semi-axes, polygons mitred; rounded
    rectangles on every side with corner radius max(r - offset, 0) (the exact offset curve)."""
    values = dict(shape.values, axis='z', sidewall_angle=0.0, z0=None, z1=None)
    if offset and shape.kind in ('rectangle', 'rounded_rectangle'):
        values.update(x0=values['x0'] + offset, y0=values['y0'] + offset, x1=values['x1'] - offset,
                      y1=values['y1'] - offset)
        if shape.kind == 'rounded_rectangle':
            values['r'] = max(values['r'] - offset, 0.0)
    elif offset and shape.kind == 'circle':
        values['r'] -= offset
    elif offset and shape.kind == 'ellipse':
        values.update(a=values['a'] - offset, b=values['b'] - offset)
    elif offset:
        vertices = np.asarray(values['points'], dtype=np.float64)
        values['points'] = [tuple(map(float, vertex)) for vertex in vertices + offset * _inward_mitres(vertices)]
        if values.get('corner_points'):
            corners, radii = _offset_corners(values, offset)
            values.update(corner_points=[tuple(corner) for corner in corners.tolist()], corner_radii=radii.tolist())
    return ResolvedShape(shape.name, shape.kind, values)


def _footprint(shape) -> ResolvedShape:
    """Plain xy shape of a non-plain prism's footprint: a taper's wider end, the box of an x / y extrusion (its ends
    across the first-coordinate range of its plane shape; tapered: that range swept along the axis, a polygon)."""
    values = shape.values
    axis = _axis(values)
    if axis == 'z':
        return _plane_shape(shape, _widest_offset(values))
    start, end = values['z0'], values['z1']
    tan_angle = _taper_tan(values)
    if tan_angle:
        offset_shape = _plane_offsetter(shape)

        def first_range(level):
            plane = offset_shape((level - start) * tan_angle)
            return [bounding_box(shape.name, {shape.name: plane})[0::2]]

        polyline = _swept_polygons(np.linspace(start, end, _TAPER_LEVELS + 1), first_range)[0]
        return _model_polygon(shape.name, polyline, axis)
    u_lo, _, u_hi, _ = bounding_box(shape.name, {shape.name: _plane_shape(shape)})
    return _rectangle(shape.name, (start, u_lo, end, u_hi) if axis == 'x' else (u_lo, start, u_hi, end))


def axis_parallel_faces(name, resolved) -> dict:
    """{axis: face positions [m]} of the object's flat faces normal to x / y / z (mesh snap nodes): rectangle / box
    sides and set prism / cylinder ends along their axis; tilted walls, curves, spheres, points, lines and composites
    give none."""
    shape = _shape(name, resolved)
    values = shape.values
    if shape.kind == 'box':
        return {axis: (values[f'{axis}0'], values[f'{axis}1']) for axis in ('x', 'y', 'z')}
    if shape.kind not in PRISM_KINDS + ('cylinder_z',):
        return {}
    axis = _axis(values)
    faces = {axis: tuple(values[end] for end in ('z0', 'z1') if values.get(end) is not None)}
    if shape.kind == 'rectangle' and not values.get('sidewall_angle'):
        first, second = _PLANE_AXES[axis]
        faces.update({first: (values['x0'], values['x1']), second: (values['y0'], values['y1'])})
    elif shape.kind == 'rounded_rectangle' and not values.get('sidewall_angle'):   # flat sides of non-zero length
        first, second = _PLANE_AXES[axis]
        diameter = 2.0 * values['r'] * (1.0 + _RADIUS_SLACK)
        if values['y1'] - values['y0'] > diameter:
            faces[first] = (values['x0'], values['x1'])
        if values['x1'] - values['x0'] > diameter:
            faces[second] = (values['y0'], values['y1'])
    return faces


def cross_section_key(name, resolved, z):
    """Hashable key equal for heights where the object's cross-section is identical (plain prisms: inside or not;
    spheres: the slab radius; tapers: the offset; x / y extrusions: the crossing intervals, tapered the height;
    composites: their inputs' keys): consecutive z cells with equal keys share one 2D mask."""
    shape = _shape(name, resolved)
    kind = GEOMETRY_KINDS[shape.kind]
    if shape.kind == 'array':   # x / y moves keep where a copy's key changes: one column of copies along z decides
        layer = shape.values['nx'] * shape.values['ny']
        return tuple(cross_section_key(item, resolved, z) for item in shape.values['inputs'][::layer])
    if kind.composite:
        return tuple(cross_section_key(item, resolved, z) for item in composite_inputs(kind, shape.values))
    return _section(shape, z)[0]


def cross_section_runs(names, resolved, z_centres) -> list:
    """[(k_start, k_stop)] runs of consecutive z cells (1D float32 centres) over which every named domain object keeps
    its cross-section (cross_section_key): one 2D rasterisation per run (3D build, per z-slab)."""
    runs, previous = [], object()
    for k, z in enumerate(z_centres):
        key = tuple(cross_section_key(name, resolved, z) for name in names)
        if runs and key == previous:
            runs[-1][1] = k + 1
        else:
            runs.append([k, k + 1])
        previous = key
    return [tuple(run) for run in runs]


def z_extent(name, resolved) -> tuple:
    """(z_lo, z_hi) [m] of the object, -inf / inf for open prism ends (x / y extrusions: the second-coordinate range of
    their plane shape); points / lines (z, z), (-inf, inf) when unset."""
    shape = _shape(name, resolved)
    values = shape.values
    kind = shape.kind
    if kind == 'sphere':
        return (values['cz'] - values['r'], values['cz'] + values['r'])
    if kind in PRISM_KINDS and _axis(values) != 'z':
        _, v_lo, _, v_hi = bounding_box(name, {name: _plane_shape(shape, _widest_offset(values))})
        return (v_lo, v_hi)
    if kind in ('point', 'line'):
        return (-math.inf, math.inf) if values.get('z') is None else (values['z'], values['z'])
    if kind == SHEET_KIND:
        heights = _sheet_points(values)[:, 2]
        return (float(heights.min()), float(heights.max()))
    if kind in UNION_KINDS + ('intersection',):
        inputs = values['inputs'] if kind != 'array' else [values['inputs'][0], values['inputs'][-1]]
        extents = [z_extent(item, resolved) for item in inputs]
        if kind in UNION_KINDS:
            return (min(lo for lo, _ in extents), max(hi for _, hi in extents))
        z_lo = max(lo for lo, _ in extents)
        return (z_lo, max(z_lo, min(hi for _, hi in extents)))
    if kind == 'difference':
        return z_extent(values['base'], resolved)
    z0, z1 = values.get('z0'), values.get('z1')
    return (-math.inf if z0 is None else z0, math.inf if z1 is None else z1)


def point_z(values, size_z) -> float:
    """Height [m] of a 3D point / line: its z param, mid-height size_z / 2 when None."""
    return 0.5 * float(size_z) if values.get('z') is None else float(values['z'])


def rasterize_box(name, resolved, x_centres, y_centres, z_centres, xp) -> tuple:
    """((slice x, slice y, slice z), fresh bool mask cropped to it) of a 3D domain object on the 1D numpy float32
    centres: one rasterize_window per distinct cross-section (no full-grid temporaries)."""
    window = box_window(name, resolved, x_centres, y_centres, z_centres)
    window_xy, window_z = window[:2], window[2]
    mask = xp.zeros(_window_shape(window), dtype=bool)
    sections = {}
    for offset, k in enumerate(range(window_z.start, window_z.stop)):
        key = cross_section_key(name, resolved, z_centres[k])
        if key not in sections:
            sections[key] = rasterize_window(name, resolved, x_centres, y_centres, xp, z=z_centres[k])
        section_window, section_mask = sections[key]
        overlap = _intersect_windows(section_window, window_xy)
        if 0 not in _window_shape(overlap):
            mask[_relative_window(overlap, window_xy) + (offset,)] = section_mask[_relative_window(overlap,
                                                                                                  section_window)]
    return window, mask


def _offset_plane_inside(plane, offset, u, v):
    """Points (u, v) inside a plain 2D shape offset inward by the per-point `offset` [m] (_plane_shape rules:
    rectangles on every side, rounded rectangles also r - offset, circle radius, both ellipse semi-axes, polygons
    mitred per vertex; even-odd polygons)."""
    values = plane.values
    if plane.kind == 'rectangle':
        return ((u >= values['x0'] + offset) & (u < values['x1'] - offset) & (v >= values['y0'] + offset)
                & (v < values['y1'] - offset))
    if plane.kind == 'rounded_rectangle':
        return _rounded_inside(values, offset, u, v, np)
    if plane.kind == 'circle':
        radius = values['r'] - offset
        return (radius >= 0.0) & ((u - values['cx']) ** 2 + (v - values['cy']) ** 2 <= radius ** 2)
    if plane.kind == 'ellipse':
        angle = math.radians(values['angle'])
        offset_u, offset_v = u - values['cx'], v - values['cy']
        semi_a, semi_b = values['a'] - offset, values['b'] - offset
        local_u = (offset_u * math.cos(angle) + offset_v * math.sin(angle)) / np.where(semi_a > 0.0, semi_a, 1.0)
        local_v = (offset_v * math.cos(angle) - offset_u * math.sin(angle)) / np.where(semi_b > 0.0, semi_b, 1.0)
        return (semi_a > 0.0) & (semi_b > 0.0) & (local_u ** 2 + local_v ** 2 <= 1.0)
    vertices = np.asarray(values['points'], dtype=np.float64)
    mitres = _inward_mitres(vertices)
    shape = np.shape(v)
    if not np.size(v):
        return np.zeros(shape, dtype=bool)
    # with the points sorted along v an edge meets only the run between the heights it sweeps over
    order = np.argsort(v, axis=None)
    u, v, offset = np.ravel(u)[order], np.ravel(v)[order], np.ravel(offset)[order]
    heights = np.stack([vertices[:, 1] + limit * mitres[:, 1] for limit in (offset.min(), offset.max())])
    heights = np.concatenate([heights, np.roll(heights, -1, axis=1)])
    first, stop = np.searchsorted(v, heights.min(axis=0)), np.searchsorted(v, heights.max(axis=0), side='right')
    toggled = np.zeros(len(v), dtype=bool)
    for index in np.flatnonzero(stop > first).tolist():
        following = (index + 1) % len(vertices)
        run = slice(first[index], stop[index])
        run_v, run_offset = v[run], offset[run]
        start_u = vertices[index, 0] + run_offset * mitres[index, 0]
        start_v = vertices[index, 1] + run_offset * mitres[index, 1]
        end_u = vertices[following, 0] + run_offset * mitres[following, 0]
        end_v = vertices[following, 1] + run_offset * mitres[following, 1]
        straddles = (run_v < start_v) != (run_v < end_v)
        rise = np.where(straddles, end_v - start_v, 1.0)
        toggled[run] ^= straddles & (u[run] < start_u + (run_v - start_v) * (end_u - start_u) / rise)
    inside = np.empty(len(v), dtype=bool)
    inside[order] = toggled
    return inside.reshape(shape)


def contains_points_3d(name, resolved, x, y, z) -> np.ndarray:
    """Host bool per 3D point (1D float64 x, y, z [m]) inside a domain object by the build's inclusion rules (spheres
    and circles closed, prisms half-open along their axis); tapered prisms offset per point (_offset_plane_inside);
    composites recurse. Any equal-shaped arrays. Tetrahedron element tags (model.tetrahedral_meshing) and the 3D
    conformal locator (boundary_locator)."""
    shape = _shape(name, resolved)
    values = shape.values
    kind = GEOMETRY_KINDS[shape.kind]
    if kind.entity_kind != 'domain':
        raise ValueError(f'contains_points_3d: {name!r} is a {shape.kind} object; only domain objects hold points')
    if shape.kind == 'difference':
        inside = contains_points_3d(values['base'], resolved, x, y, z)
        for other in values['subtract']:
            inside &= ~contains_points_3d(other, resolved, x, y, z)
        return inside
    if shape.kind == 'array' and len(values['inputs']) >= _BUCKETED_COPIES:
        coordinates = tuple(np.asarray(axis, dtype=np.float64).reshape(-1) for axis in (x, y, z))
        inside = _array_points(shape, resolved, coordinates,
                               lambda copy, at: contains_points_3d(copy, resolved, *at), np)
        if inside is not None:
            return inside.reshape(np.shape(x))
    if shape.kind == 'union' and len(values['inputs']) >= _BUCKETED_COPIES:
        coordinates = tuple(np.asarray(axis, dtype=np.float64).reshape(-1) for axis in (x, y, z))
        return _union_points(values['inputs'], resolved, coordinates,
                             lambda item, at: contains_points_3d(item, resolved, *at), np).reshape(np.shape(x))
    if kind.composite:
        masks = [contains_points_3d(item, resolved, x, y, z) for item in values['inputs']]
        return np.logical_or.reduce(masks) if shape.kind in UNION_KINDS else np.logical_and.reduce(masks)
    if shape.kind == 'sphere':
        return (x - values['cx']) ** 2 + (y - values['cy']) ** 2 + (z - values['cz']) ** 2 <= values['r'] ** 2
    axis = _axis(values) if shape.kind in PRISM_KINDS else 'z'
    along = {'x': x, 'y': y, 'z': z}[axis]
    first, second = ({'x': x, 'y': y, 'z': z}[model_axis] for model_axis in _PLANE_AXES[axis])
    tan_angle = _taper_tan(values)
    if tan_angle:   # tapers have both ends set; the shape as given sits at min(z0, z1)
        bottom, top = min(values['z0'], values['z1']), max(values['z0'], values['z1'])
        offset = (along - bottom) * tan_angle
        return (along >= bottom) & (along < top) & _offset_plane_inside(_plane_shape(shape), offset, first, second)
    inside = np.asarray(rasterize(name, {name: _plane_shape(shape) if axis != 'z' else shape}, first, second, np),
                        dtype=bool)
    if values.get('z0') is not None:
        inside &= along >= values['z0']
    if values.get('z1') is not None:
        inside &= along < values['z1']
    return inside


def box_window(name, resolved, x_centres, y_centres, z_centres) -> tuple:
    """(slice x, slice y, slice z) of the cells (1D numpy centres) a 3D object's bounding box can cover."""
    x0, y0, x1, y1 = bounding_box(name, resolved)
    z_lo, z_hi = z_extent(name, resolved)
    return (_centre_window(x_centres, x0, x1), _centre_window(y_centres, y0, y1),
            _centre_window(z_centres, max(z_lo, float(z_centres[0])), min(z_hi, float(z_centres[-1]))))


# ---- vertical sections (3D side views: z-stack objects cut by x = const or y = const) ----
def _check_cut(cut) -> tuple:
    """(axis, position) of a vertical cut: plane x = position (axis 'x', u = y) or y = position (axis 'y', u = x)."""
    axis, position = cut
    if axis not in ('x', 'y'):
        raise ValueError(f"cut axis must be 'x' or 'y', got {axis!r}")
    position = float(position)
    if not math.isfinite(position):
        raise ValueError(f'cut position must be finite, got {position}')
    return axis, position


def _along_across(axis, point_x, point_y) -> tuple:
    """(u, across) of a drawing-plane point on the vertical cut along axis (u as in _check_cut)."""
    return (point_x, point_y) if axis == 'y' else (point_y, point_x)


def _line_intervals(shape, axis, position) -> list:
    """[(u_lo, u_hi)] where the cut line crosses the xy shape of a box / prism / cylinder_z (u as in _check_cut;
    rectangles half-open across the line, circles / ellipses closed, polygons even-odd)."""
    values = shape.values
    kind = shape.kind
    along_x = axis == 'y'
    if kind in _BOX_LIKE_KINDS:
        u0, across_0 = _along_across(axis, values['x0'], values['y0'])
        u1, across_1 = _along_across(axis, values['x1'], values['y1'])
        return [(u0, u1)] if across_0 <= position < across_1 else []
    if kind == 'rounded_rectangle':   # the corner arcs pull the ends in by r - sqrt(r^2 - depth^2)
        u0, across_0 = _along_across(axis, values['x0'], values['y0'])
        u1, across_1 = _along_across(axis, values['x1'], values['y1'])
        if not across_0 <= position < across_1:
            return []
        radius = values['r']
        depth = max(across_0 + radius - position, position - (across_1 - radius), 0.0)
        inset = radius - math.sqrt(max(radius * radius - depth * depth, 0.0))
        return [(u0 + inset, u1 - inset)]
    if kind in ('circle', 'cylinder_z'):
        centre_u, centre_across = _along_across(axis, values['cx'], values['cy'])
        offset = position - centre_across
        if offset * offset > values['r'] ** 2:
            return []
        half_chord = math.sqrt(values['r'] ** 2 - offset * offset)
        return [(centre_u - half_chord, centre_u + half_chord)]
    if kind == 'ellipse':   # swapping x and y turns the semi-axis a from angle to 90 deg - angle
        centre_u, centre_across = _along_across(axis, values['cx'], values['cy'])
        angle = math.radians(values['angle'] if along_x else 90.0 - values['angle'])
        cos_angle, sin_angle = math.cos(angle), math.sin(angle)
        inverse_a2, inverse_b2 = values['a'] ** -2, values['b'] ** -2
        offset = position - centre_across
        quadratic = cos_angle ** 2 * inverse_a2 + sin_angle ** 2 * inverse_b2
        linear = 2.0 * offset * cos_angle * sin_angle * (inverse_a2 - inverse_b2)
        constant = offset * offset * (sin_angle ** 2 * inverse_a2 + cos_angle ** 2 * inverse_b2) - 1.0
        discriminant = linear * linear - 4.0 * quadratic * constant
        if discriminant < 0.0:
            return []
        root = math.sqrt(discriminant)
        return [(centre_u + (-linear - root) / (2.0 * quadratic), centre_u + (-linear + root) / (2.0 * quadratic))]
    if kind in POLYGON_KINDS:
        points = [_along_across(axis, point_x, point_y) for point_x, point_y in values['points']]
        crossings = []
        for index, (u_a, across_a) in enumerate(points):
            u_b, across_b = points[(index + 1) % len(points)]
            if across_a != across_b and (position < across_a) != (position < across_b):
                crossings.append(u_a + (position - across_a) * ((u_b - u_a) / (across_b - across_a)))
        crossings.sort()
        return list(zip(crossings[0::2], crossings[1::2]))
    raise ValueError(f'vertical section: unsupported geometry kind {kind!r}')


def vertical_section(name, resolved, cut, size_z, tolerance=0.0, n_segments=128) -> list:
    """Float64 (N, 2) polylines in (u, z) [m] of the object on the vertical cut (axis, position) (u as in _check_cut):
    boxes / prisms / cylinders closed rectangles (open ends clamped to [0, size_z]), tapers sampled trapezoids, x / y
    extrusions their plane shape or rectangles (tapered: offset shape or sampled sweeps), spheres circles; points one vertex within tolerance of the cut, lines a
    segment lying in it or their crossing vertex; [] for composites and misses."""
    axis, position = _check_cut(cut)
    shape = _shape(name, resolved)
    values = shape.values
    kind = shape.kind
    if GEOMETRY_KINDS[kind].composite:
        return []
    if kind == SHEET_KIND:
        return _sheet_vertical_section(values, axis, position)
    if kind == 'point':
        u, across = _along_across(axis, values['x'], values['y'])
        return [np.array([[u, point_z(values, size_z)]])] if abs(across - position) <= tolerance else []
    if kind == 'line':
        height = point_z(values, size_z)
        u0, across_0 = _along_across(axis, values['x0'], values['y0'])
        u1, across_1 = _along_across(axis, values['x1'], values['y1'])
        if abs(across_0 - position) <= tolerance and abs(across_1 - position) <= tolerance:
            return [np.array([[u0, height], [u1, height]])]
        if across_0 != across_1 and min(across_0, across_1) <= position <= max(across_0, across_1):
            return [np.array([[u0 + (position - across_0) * ((u1 - u0) / (across_1 - across_0)), height]])]
        return []
    if kind == 'sphere':
        centre_u, centre_across = _along_across(axis, values['cx'], values['cy'])
        offset = position - centre_across
        if offset * offset > values['r'] ** 2:
            return []
        radius = math.sqrt(values['r'] ** 2 - offset * offset)
        theta = np.linspace(0.0, 2.0 * np.pi, int(n_segments) + 1)
        polyline = np.column_stack([centre_u + radius * np.cos(theta), values['cz'] + radius * np.sin(theta)])
        polyline[-1] = polyline[0]
        return [polyline]
    if kind in PRISM_KINDS and _axis(values) != 'z':
        return _extrusion_vertical_section(shape, axis, position, n_segments)
    if not is_plain(shape):
        return _taper_vertical_section(shape, axis, position, size_z, n_segments)
    z_lo, z_hi = z_extent(name, resolved)
    z_lo, z_hi = max(z_lo, 0.0), min(z_hi, float(size_z))
    if not z_lo < z_hi:
        return []
    return [np.array([[u0, z_lo], [u1, z_lo], [u1, z_hi], [u0, z_hi], [u0, z_lo]], dtype=np.float64)
            for u0, u1 in _crossing_intervals(shape, axis, position)]


def _extrusion_vertical_section(shape, cut_axis, position, n_segments) -> list:
    """vertical_section of a prism extruded along x / y: a cut normal to its axis shows the plane shape (between the
    ends, half-open; tapered: offset at the cut), a cut along it one rectangle per interval of the plane shape across
    the cut position (tapered: those intervals swept along the axis in n_segments steps)."""
    values = shape.values
    start, end = values['z0'], values['z1']
    tan_angle = _taper_tan(values)
    offset_shape = _plane_offsetter(shape)
    if cut_axis == _axis(values):
        if not start <= position < end:
            return []
        return outline(shape.name, {shape.name: offset_shape((position - start) * tan_angle)}, n_segments)
    levels = np.linspace(start, end, int(n_segments) + 1 if tan_angle else 2)
    polygons = _swept_polygons(levels, lambda level: _crossing_intervals(offset_shape((level - start) * tan_angle),
                                                                         'x', position))
    return [np.ascontiguousarray(polygon[:, ::-1]) for polygon in polygons]   # (v, s) -> (u = s, z = v)


def _taper_vertical_section(shape, cut_axis, position, size_z, n_levels) -> list:
    """vertical_section of a tapered z prism sampled at n_levels + 1 heights over its ends (clamped to [0, size_z]):
    per run of heights crossing the cut in equally many intervals, one closed polyline per interval."""
    values = shape.values
    z_lo, z_hi = max(values['z0'], 0.0), min(values['z1'], float(size_z))
    if not z_lo < z_hi:
        return []
    tan_angle = _taper_tan(values)
    offset_shape = _plane_offsetter(shape)
    return _swept_polygons(np.linspace(z_lo, z_hi, int(n_levels) + 1), lambda height: _crossing_intervals(
        offset_shape((height - values['z0']) * tan_angle), cut_axis, position))


def _cut_line_centres(axis, position, u_centres) -> tuple:
    """1D (x centres, y centres) of the cut line: u_centres along the line, the one position across it."""
    line = np.array([position], dtype=np.float64)
    return (u_centres, line) if axis == 'y' else (line, u_centres)


def section_mask(name, resolved, cut, u_centres, z_centres) -> np.ndarray:
    """Bool (len(u_centres), len(z_centres)) mask of a domain object on the vertical cut (axis, position) at 1D numpy
    centres; one rasterize_window per distinct cross-section (cross_section_runs)."""
    axis, position = _check_cut(cut)
    x_centres, y_centres = _cut_line_centres(axis, position, np.asarray(u_centres, dtype=np.float64))
    mask = np.zeros((len(u_centres), len(z_centres)), dtype=bool)
    for k_start, k_stop in cross_section_runs([name], resolved, z_centres):
        window, cropped = rasterize_window(name, resolved, x_centres, y_centres, np, z=z_centres[k_start])
        row = np.zeros((x_centres.size, y_centres.size), dtype=bool)
        row[window] = cropped
        mask[:, k_start:k_stop] = row.reshape(-1, 1)
    return mask


# ---- surface faces (3D preview, view_3d C: the continuous shape, so it reads prism values beside _section) ----
_AXIS_INDEX = {'x': 0, 'y': 1, 'z': 2}


def surface_faces(name, resolved, size, n_segments=48) -> tuple:
    """(faces, edges) of a primitive 3D domain object or a sheet clipped to the physical box size = (size_x, size_y,
    size_z) [m]: faces = float64 (N, 3) planar polygons [m], edges = float64 (M, 3) polylines of cap rims and polygon
    corners (a CAD solid: its bounding box; a sheet: its polygon and outline)."""
    shape = _shape(name, resolved)
    size = tuple(float(length) for length in size)
    if shape.kind == 'sphere':
        faces, edges = _sphere_faces(shape.values, n_segments), []
    elif shape.kind == SHEET_KIND:
        corners = _sheet_points(shape.values)
        faces, edges = [corners], [np.vstack([corners, corners[:1]])]
    elif shape.kind in PRISM_KINDS + ('box', 'cylinder_z', CAD_KIND):
        faces, edges = _prism_faces(shape, size, n_segments)
    else:
        raise ValueError(f'surface_faces: {shape.kind!r} is not a primitive domain object')
    clipped_faces = [face for face in (_clip_polygon(face, size) for face in faces) if face is not None]
    return clipped_faces, [piece for polyline in edges for piece in _clip_polyline(polyline, size)]


# ---- sheets (entity kind 'sheet': zero-thickness planes; drawing only, the mesher embeds them) ----
def sheet_plane(values) -> tuple:
    """(normal axis index 0 / 1 / 2, (first, second) in-plane model axis indices) of a resolved sheet's values (the
    prism extrusion-axis convention, plane_axes)."""
    normal = values['normal']
    return _AXIS_INDEX[normal], tuple(_AXIS_INDEX[axis] for axis in _PLANE_AXES[normal])


def _sheet_points(values) -> np.ndarray:
    """Float64 (n, 3) model coordinates [m] of a resolved sheet's polygon vertices."""
    normal, (first, second) = sheet_plane(values)
    polygon = np.asarray(values['polygon'], dtype=np.float64)
    points = np.empty((len(polygon), 3), dtype=np.float64)
    points[:, first], points[:, second], points[:, normal] = polygon[:, 0], polygon[:, 1], values['position']
    return points


def _sheet_crossings(values, level) -> list:
    """[(u_lo, u_hi)] where the line second axis = level crosses a sheet's polygon (first in-plane axis)."""
    plane = ResolvedShape('sheet', 'polygon', {'points': [tuple(point) for point in values['polygon']]})
    return _crossing_intervals(plane, 'y', level)


def _sheet_outline(values, z) -> list:
    """outline of a sheet: z None (the footprint): its polygon (z-normal) or the segment it covers in the x-y plane (x /
    y normal); at height z the polygon of a z-normal sheet in that plane (relative _SHEET_PLANE_RTOL), the segments
    where an x / y-normal sheet crosses z."""
    normal, position = values['normal'], values['position']
    if normal == 'z':
        if z is not None and abs(float(z) - position) > _SHEET_PLANE_RTOL * max(abs(float(z)), abs(position)):
            return []
        corners = _sheet_points(values)[:, :2]
        return [np.vstack([corners, corners[:1]])]
    if z is None:
        polygon = np.asarray(values['polygon'], dtype=np.float64)
        intervals = [(float(polygon[:, 0].min()), float(polygon[:, 0].max()))]
    else:
        intervals = _sheet_crossings(values, float(z))
    if normal == 'x':
        return [np.array([[position, lo], [position, hi]], dtype=np.float64) for lo, hi in intervals]
    return [np.array([[lo, position], [hi, position]], dtype=np.float64) for lo, hi in intervals]


def _sheet_vertical_section(values, cut_axis, cut_position) -> list:
    """vertical_section of a sheet on the cut (axis, position) (u as in _check_cut): its polygon when it lies in the
    cut plane, else the segments where the cut plane crosses it ([] when it misses)."""
    normal, position = values['normal'], values['position']
    if normal == 'z':   # horizontal: the crossing intervals of the cut line at its height
        polygon = ResolvedShape('sheet', 'polygon', {'points': [tuple(point) for point in values['polygon']]})
        return [np.array([[lo, position], [hi, position]], dtype=np.float64)
                for lo, hi in _crossing_intervals(polygon, cut_axis, cut_position)]
    if normal == cut_axis:   # in the cut plane: (first axis, z) is (u, z)
        if position != cut_position:
            return []
        polygon = np.asarray(values['polygon'], dtype=np.float64)
        return [np.vstack([polygon, polygon[:1]])]
    # vertical, across the cut: the cut crosses its horizontal in-plane axis at cut_position, z intervals there
    rotated = ResolvedShape('sheet', 'polygon', {'points': [(v, u) for u, v in values['polygon']]})
    return [np.array([[position, lo], [position, hi]], dtype=np.float64)
            for lo, hi in _crossing_intervals(rotated, 'y', cut_position)]


def _prism_faces(shape, size, n_segments, clamped=True) -> tuple:
    """Unclipped (faces, edge polylines) of a prism / box / cylinder_z: caps at its ends along the axis (open ends and
    ends beyond the domain at the domain faces, with the taper offset of that height), side quads between matching cap
    vertices (offsets are linear in the height, so they are exact), closed cap rims and rectangle / polygon corners.
    clamped False (fab exports): set ends stay where they are drawn and rectangles keep their sides beyond the domain
    (open ends still at the domain faces)."""
    values = shape.values
    axis = _axis(values) if shape.kind in PRISM_KINDS else 'z'
    first, second = (_AXIS_INDEX[plane_axis] for plane_axis in _PLANE_AXES[axis])
    along = _AXIS_INDEX[axis]
    start = 0.0 if values.get('z0') is None else (max(values['z0'], 0.0) if clamped else values['z0'])
    end = size[along] if values.get('z1') is None else (min(values['z1'], size[along]) if clamped else values['z1'])
    if not start < end:
        return [], []
    plane_kind = {'box': 'rectangle', 'cylinder_z': 'circle', CAD_KIND: 'rectangle'}.get(shape.kind, shape.kind)
    plane = ResolvedShape(shape.name, plane_kind, values)
    tan_angle = _taper_tan(values)
    if plane_kind == 'rectangle' and not tan_angle and clamped:   # closed caps where it leaves the box
        bounds = dict(x0=max(values['x0'], 0.0), y0=max(values['y0'], 0.0), x1=min(values['x1'], size[first]),
                      y1=min(values['y1'], size[second]))
        if not (bounds['x0'] < bounds['x1'] and bounds['y0'] < bounds['y1']):
            return [], []
        plane = ResolvedShape(shape.name, 'rectangle', dict(values, **bounds))
    rings = []
    for height in (start, end):
        offset = (height - values['z0']) * tan_angle if tan_angle else 0.0
        if plane_kind == 'rounded_rectangle':   # equal vertex counts at both caps, also where a taper ends the arcs
            polyline = _rounded_outline_points(_plane_shape(plane, offset).values, max(1, math.ceil(n_segments / 4)))
        elif values.get('corner_points'):
            polyline = np.array(_sampled_pieces(rounded_polygon_pieces(_plane_shape(plane, offset).values),
                                                2.0 * math.pi / n_segments))
        else:
            polyline = outline(shape.name, {shape.name: _plane_shape(plane, offset)}, n_segments)[0][:-1]
        ring = np.empty((len(polyline), 3), dtype=np.float64)
        ring[:, first], ring[:, second], ring[:, along] = polyline[:, 0], polyline[:, 1], height
        rings.append(ring)
    bottom, top = rings
    following = np.roll(np.arange(len(bottom)), -1)
    sides = np.stack([bottom, bottom[following], top[following], top], axis=1)    # (n, 4, 3) quads
    edges = [np.vstack([ring, ring[:1]]) for ring in rings]
    if plane_kind in ('rectangle', 'polygon') and not values.get('corner_points'):
        edges.extend(np.stack([bottom, top], axis=1))
    return [bottom, top] + list(sides), edges


def _sphere_faces(values, n_segments) -> list:
    """Lat-long quads of a sphere (n_segments around, the pole rows degenerate to triangles)."""
    n_around = max(8, int(n_segments))
    n_rows = max(4, n_around // 3)
    polar = np.linspace(0.0, np.pi, n_rows + 1)[:, None]
    azimuth = np.linspace(0.0, 2.0 * np.pi, n_around + 1)[None, :]
    radius = values['r']
    grid = np.stack([values['cx'] + radius * np.sin(polar) * np.cos(azimuth),
                     values['cy'] + radius * np.sin(polar) * np.sin(azimuth),
                     values['cz'] + radius * np.cos(polar) * np.ones_like(azimuth)], axis=-1)   # (rows+1, around+1, 3)
    corners = np.stack([grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]], axis=2)
    return list(corners.reshape(-1, 4, 3))


def _clip_polygon(polygon, size):
    """(N, 3) planar polygon clipped to the box [0, size] per axis (Sutherland-Hodgman); None when < 3 vertices stay."""
    points = np.asarray(polygon, dtype=np.float64)
    for axis in range(3):
        for sign, bound in ((1.0, 0.0), (-1.0, size[axis])):
            inside_distance = sign * (points[:, axis] - bound)
            outside = inside_distance < 0.0
            if not outside.any():
                continue
            if outside.all():
                return None
            following = np.roll(points, -1, axis=0)
            following_distance = np.roll(inside_distance, -1)
            kept = []
            for point, next_point, distance, next_distance in zip(points, following, inside_distance,
                                                                  following_distance):
                if distance >= 0.0:
                    kept.append(point)
                if (distance >= 0.0) != (next_distance >= 0.0):
                    kept.append(point + (distance / (distance - next_distance)) * (next_point - point))
            points = np.array(kept)
    return points if len(points) >= 3 else None


def _clip_segment(start, end, size):
    """(2, 3) part of the segment start -> end inside the box [0, size] per axis (Liang-Barsky), None when it misses."""
    start, end = np.asarray(start, dtype=np.float64), np.asarray(end, dtype=np.float64)
    delta = end - start
    t_enter, t_leave = 0.0, 1.0
    for axis in range(3):
        for direction, room in ((-delta[axis], start[axis]), (delta[axis], size[axis] - start[axis])):
            if direction == 0.0:
                if room < 0.0:
                    return None
            elif direction < 0.0:
                t_enter = max(t_enter, room / direction)
            else:
                t_leave = min(t_leave, room / direction)
    if t_enter > t_leave:
        return None
    return np.array([start if t_enter == 0.0 else start + t_enter * delta,     # unclipped ends stay exact, so
                     end if t_leave == 1.0 else start + t_leave * delta])       # _clip_polyline can join them


def _clip_polyline(polyline, size) -> list:
    """(M, 3) polyline clipped to the box [0, size] per axis: the pieces inside, consecutive clipped segments joined."""
    pieces, current = [], None
    for start, end in zip(polyline[:-1], polyline[1:]):
        segment = _clip_segment(start, end, size)
        if segment is None:
            current = None
            continue
        if current is not None and np.array_equal(current[-1], segment[0]):
            current.append(segment[1])
        else:
            current = [segment[0], segment[1]]
            pieces.append(current)
    return [np.array(piece, dtype=np.float64) for piece in pieces]


# ---- perimeters ----
def _neighbour_covered(mask, xp, wrap_y=False):
    """Four bool arrays: is the -x / +x / -y / +y neighbour inside mask (beyond the array edge counts as inside; wrap_y:
    beyond a y edge follow the cells of the other one)."""
    covered_x_lo = xp.ones_like(mask)
    covered_x_lo[1:, :] = mask[:-1, :]
    covered_x_hi = xp.ones_like(mask)
    covered_x_hi[:-1, :] = mask[1:, :]
    covered_y_lo = xp.ones_like(mask)
    covered_y_lo[:, 1:] = mask[:, :-1]
    covered_y_hi = xp.ones_like(mask)
    covered_y_hi[:, :-1] = mask[:, 1:]
    if wrap_y:
        covered_y_lo[:, 0] = mask[:, -1]
        covered_y_hi[:, -1] = mask[:, 0]
    return covered_x_lo, covered_x_hi, covered_y_lo, covered_y_hi


def perimeter_mask(mask, xp, wrap_y=False):
    """Cells of mask with at least one 4-neighbour outside it (the array edge counts as inside; wrap_y: the y edges are
    joined, as by an angle_wrap)."""
    mask = xp.asarray(mask, dtype=bool)
    covered_x_lo, covered_x_hi, covered_y_lo, covered_y_hi = _neighbour_covered(mask, xp, wrap_y)
    return mask & ~(covered_x_lo & covered_x_hi & covered_y_lo & covered_y_hi)


def _inward_mask_gradient(mask, dx_cells, dy_cells, xp, y_width_scales=None):
    """float64 (g_x, g_y) Sobel gradient of the mask per cell over centre spacings [1/m], pointing into the mask;
    the array edge replicates (a shape crossing it continues straight). y_width_scales (nx,): physical / logical y
    widths per row (polar: r_c), dividing g_y."""
    padded = xp.pad(mask.astype(xp.float64), 1, mode='edge')
    smoothed_along_y = padded[:, :-2] + 2.0 * padded[:, 1:-1] + padded[:, 2:]
    smoothed_along_x = padded[:-2, :] + 2.0 * padded[1:-1, :] + padded[2:, :]
    widths_x = xp.pad(dx_cells, 1, mode='edge')
    widths_y = xp.pad(dy_cells, 1, mode='edge')
    centre_span_x = 0.5 * widths_x[:-2] + widths_x[1:-1] + 0.5 * widths_x[2:]
    centre_span_y = 0.5 * widths_y[:-2] + widths_y[1:-1] + 0.5 * widths_y[2:]
    gradient_x = (smoothed_along_y[2:, :] - smoothed_along_y[:-2, :]) / centre_span_x[:, None]
    gradient_y = (smoothed_along_x[:, 2:] - smoothed_along_x[:, :-2]) / centre_span_y[None, :]
    if y_width_scales is not None:
        gradient_y = gradient_y / xp.asarray(y_width_scales, dtype=xp.float64)[:, None]
    return gradient_x, gradient_y


def _boundary_normal_components(mask, exposed_sides, dx_cells, dy_cells, xp, y_width_scales=None):
    """float64 (|n_x|, |n_y|) per cell: the Sobel gradient summed over the 3x3 perimeter cells sharing an exposed
    side; 1, 1 (staircase) on thin cells (both sides of an axis exposed) and right-angle axis-aligned corners."""
    nx, ny = mask.shape

    def neighbour(padded, offset_x, offset_y):
        return padded[1 + offset_x:1 + offset_x + nx, 1 + offset_y:1 + offset_y + ny]

    exposed_x_lo, exposed_x_hi, exposed_y_lo, exposed_y_hi = exposed_sides
    keeps_staircase = (exposed_x_lo & exposed_x_hi) | (exposed_y_lo & exposed_y_hi)
    padded_mask = xp.pad(mask, 1, mode='edge')
    for side_x, exposed_x in ((-1, exposed_x_lo), (1, exposed_x_hi)):
        for side_y, exposed_y in ((-1, exposed_y_lo), (1, exposed_y_hi)):
            # both exposed faces continue straight along their edge: a rectangle corner, whose staircase is exact
            x_face_continues = neighbour(padded_mask, 0, -side_y) & ~neighbour(padded_mask, side_x, -side_y)
            y_face_continues = neighbour(padded_mask, -side_x, 0) & ~neighbour(padded_mask, -side_x, side_y)
            keeps_staircase |= exposed_x & exposed_y & x_face_continues & y_face_continues
    sources = ~keeps_staircase
    gradient_x, gradient_y = _inward_mask_gradient(mask, dx_cells, dy_cells, xp, y_width_scales)
    padded_gradient_x = xp.pad(gradient_x, 1)
    padded_gradient_y = xp.pad(gradient_y, 1)
    padded_source_sides = [xp.pad(side & sources, 1) for side in exposed_sides]
    summed_x = xp.zeros_like(gradient_x)
    summed_y = xp.zeros_like(gradient_y)
    for offset_x in (-1, 0, 1):
        for offset_y in (-1, 0, 1):
            shares_side = xp.zeros_like(mask)
            for side, padded_side in zip(exposed_sides, padded_source_sides):
                shares_side |= side & neighbour(padded_side, offset_x, offset_y)
            summed_x += xp.where(shares_side, neighbour(padded_gradient_x, offset_x, offset_y), 0.0)
            summed_y += xp.where(shares_side, neighbour(padded_gradient_y, offset_x, offset_y), 0.0)
    del gradient_x, gradient_y, padded_gradient_x, padded_gradient_y, padded_source_sides
    magnitude = xp.hypot(summed_x, summed_y)
    keeps_staircase |= magnitude == 0.0
    safe_magnitude = xp.where(keeps_staircase, 1.0, magnitude)
    normal_x = xp.where(keeps_staircase, 1.0, xp.abs(summed_x) / safe_magnitude)
    normal_y = xp.where(keeps_staircase, 1.0, xp.abs(summed_y) / safe_magnitude)
    return normal_x, normal_y


def perimeter_weights(mask, dx_cells, dy_cells, xp, x_face_scales=None, y_face_scales=None, y_width_scales=None,
                      wrap_y=False):
    """float32 perimeter length / cell area [1/m] of mask cells: each exposed face times its |normal component|, so
    slanted and curved edges get their true length to ~2 % (any dx); dx_cells (nx,), dy_cells (ny,) match mask.
    x_face_scales: optional (lo, hi) float64 (nx,) factors of exposed x_lo / x_hi faces (face area x dx / volume:
    axisymmetric r_face / r_c); y_face_scales: (lo, hi) (nx, ny) factors of the y faces (WindowMetric
    y_face_volume_ratios: polar 1 / r_c); y_width_scales (nx,): physical / logical y widths of the normal estimate
    (polar r_c, dy_cells then in rad). wrap_y: the y edges are joined (angle_wrap; mask then spans the whole angle)."""
    mask = xp.asarray(mask, dtype=bool)
    dx_cells = xp.asarray(dx_cells, dtype=xp.float64)
    dy_cells = xp.asarray(dy_cells, dtype=xp.float64)
    if mask.shape != (dx_cells.size, dy_cells.size):
        raise ValueError(f'perimeter_weights: mask shape {mask.shape} does not match '
                         f'cell widths ({dx_cells.size}, {dy_cells.size})')
    if wrap_y:   # the 2 cells the stencils reach, copied from the other side
        halo = ((0, 0), (2, 2))
        if y_face_scales is not None:
            y_face_scales = tuple(xp.pad(xp.asarray(scale, dtype=xp.float32), halo, mode='wrap')
                                  for scale in y_face_scales)
        return perimeter_weights(xp.pad(mask, halo, mode='wrap'), dx_cells, xp.pad(dy_cells, 2, mode='wrap'), xp,
                                 x_face_scales, y_face_scales, y_width_scales)[:, 2:-2]
    exposed_sides = [mask & ~covered for covered in _neighbour_covered(mask, xp)]
    normal_x, normal_y = _boundary_normal_components(mask, exposed_sides, dx_cells, dy_cells, xp, y_width_scales)
    exposed_x_lo, exposed_x_hi, exposed_y_lo, exposed_y_hi = exposed_sides
    # an exposed x-face has length dy_j over area dx_i dy_j -> |n_x| / dx_i (y-faces -> |n_y| / dy_j); int8 face
    # counts and in-place float32 products keep the full-grid temporaries at 4 B/cell
    weights = normal_x.astype(xp.float32)
    del normal_x
    if x_face_scales is None:
        weights *= exposed_x_lo.astype(xp.int8) + exposed_x_hi
    else:
        lo_scale, hi_scale = (xp.asarray(scale, dtype=xp.float32)[:, None] for scale in x_face_scales)
        weights *= exposed_x_lo * lo_scale + exposed_x_hi * hi_scale
    weights *= (1.0 / dx_cells).astype(xp.float32)[:, None]
    y_weights = normal_y.astype(xp.float32)
    del normal_y
    if y_face_scales is None:
        y_weights *= exposed_y_lo.astype(xp.int8) + exposed_y_hi
    else:
        lo_scale, hi_scale = (xp.asarray(scale, dtype=xp.float32) for scale in y_face_scales)
        y_weights *= exposed_y_lo * lo_scale + exposed_y_hi * hi_scale
    y_weights *= (1.0 / dy_cells).astype(xp.float32)[None, :]
    weights += y_weights
    return weights


# ---- material preview ----
def preview_pixel_centers(extent, shape) -> tuple:
    """1D float64 (x centres (mx,), y centres (my,)) [m] of the material_preview pixels over extent, image shape."""
    x_min, x_max, y_min, y_max = extent
    n_x, n_y = shape
    return (x_min + (np.arange(n_x) + 0.5) * ((x_max - x_min) / n_x),
            y_min + (np.arange(n_y) + 0.5) * ((y_max - y_min) / n_y))


def material_paint_order(expanded_selections) -> list:
    """Material indices, lowest priority first: background materials (selection 'all'), then the others, each in list
    order, so painting in this order lets the last one win; None (failed) selections are skipped."""
    return sorted((index for index, entities in enumerate(expanded_selections) if entities is not None),
                  key=lambda index: 'all' not in expanded_selections[index])


def paint_material_index(expanded_selections, object_mask, shape, xp):
    """int16 image of 1 + winning material index (0 = none) painted in material_paint_order; object_mask(name) ->
    (window slices, cropped bool mask), or None for an entity that paints nothing (outer face, failed object)."""
    index_image = xp.zeros(shape, dtype=xp.int16)
    for material_index in material_paint_order(expanded_selections):
        entities = expanded_selections[material_index]
        if 'all' in entities:
            index_image[...] = material_index + 1
            continue
        for entity in entities:
            window_mask = object_mask(entity)
            if window_mask is not None:
                window, cropped = window_mask
                xp.copyto(index_image[window], np.int16(material_index + 1), where=cropped)
    return index_image


def domain_object_rasterizer(shapes, x_centres, y_centres, xp, z=None, reuse=None, mapped=None):
    """Cached object_mask(name) for paint_material_index on 1D host centres: rasterize_window of resolved domain
    objects (3D: their cross-section at height z; None = the xy footprint), None for anything else. reuse = a dict the
    caller keeps across heights: an object whose cross_section_key equals its last one there gets that mask again.
    mapped = (x, y) 2D drawing-plane centres of a polar / spherical window or cylindrical sector (rasterize_mapped at z;
    the 1D centres unused)."""
    cache = {}

    def object_mask(name):
        resolved = shapes.get(name)
        if resolved is None or GEOMETRY_KINDS[resolved.kind].entity_kind != 'domain':
            return None
        if name not in cache:
            key = cross_section_key(name, shapes, z) if reuse is not None and z is not None else None
            previous = reuse.get(name) if key is not None else None
            if previous is not None and previous[0] == key:
                cache[name] = previous[1]
            else:
                cache[name] = (rasterize_mapped(name, shapes, *mapped, xp, z) if mapped is not None
                               else rasterize_window(name, shapes, x_centres, y_centres, xp, z))
                if key is not None:
                    reuse[name] = (key, cache[name])
        return cache[name]
    return object_mask


def material_preview(spec, parameters, max_cells=400, shapes=None, z=None, cut=None):
    """CPU material map of the physical window: (int16 (mx, my) image of 1 + winning material index (0 = none),
    material names, extent domain_extent: (0, size_x, 0, size_y), or the sector's box with 0 outside a polar /
    spherical window); shapes = partial resolve_geometry (resolved here when None); z = the layer height of a 3D model
    (None: every object's xy footprint). cut = (axis, position) of a 3D model: the vertical section instead,
    (max_cells, max_cells) pixels over extent (0, size_u, 0, size_z) (u as in _check_cut)."""
    size_x, size_y = domain_size(spec, parameters)
    max_cells = int(max_cells)
    if max_cells < 1:
        raise ValueError('max_cells must be >= 1')
    if shapes is None:
        shapes = resolve_geometry(spec, parameters, errors={})
    expanded_selections = material_selections(spec)
    names = [material.name for material in spec.materials]
    if cut is not None:
        if z is not None:
            raise ValueError('material_preview: give a layer height z or a vertical cut, not both')
        extent = _section_extent(spec, parameters, cut, size_x, size_y)
        window_map = domain_map(spec, parameters)
        if not window_map.mapped:
            return _section_preview(shapes, expanded_selections, cut, extent, max_cells), names, extent
        # a cylindrical sector: u over the sector's drawing-plane box, 0 where the cut line leaves the sector
        box = window_map.extent()
        axis, position = _check_cut(cut)
        extent = ((box[0], box[1]) if axis == 'y' else (box[2], box[3])) + extent[2:]
        index_image = _section_preview(shapes, expanded_selections, cut, extent, max_cells)
        u_centres, _ = preview_pixel_centers(extent, index_image.shape)
        x_line, y_line = _cut_line_centres(axis, position, u_centres)
        index_image[~window_map.contains(*np.broadcast_arrays(x_line, y_line)), :] = 0
        return index_image, names, extent
    window_map = domain_map(spec, parameters)
    extent = window_map.extent()
    width, height = extent[1] - extent[0], extent[3] - extent[2]
    if window_map.line:   # one pixel row on the x axis (y = 0, the centre of the strip)
        mx, my = max_cells, 1
    elif width >= height:
        mx = max_cells
        my = min(max_cells, max(1, int(round(max_cells * height / width))))
    else:
        my = max_cells
        mx = min(max_cells, max(1, int(round(max_cells * width / height))))
    x_centres, y_centres = preview_pixel_centers(extent, (mx, my))
    index_image = paint_material_index(expanded_selections,
                                       domain_object_rasterizer(shapes, x_centres, y_centres, np, z), (mx, my), np)
    if window_map.mapped:
        index_image[~window_map.contains(x_centres[:, None], y_centres[None, :])] = 0
    return index_image, names, extent


def _section_extent(spec, parameters, cut, size_x, size_y) -> tuple:
    """(0, size_u, 0, size_z) of a vertical cut; ValueError in a 2D model."""
    size_z = domain_size_z(spec, parameters)
    if size_z is None:
        raise ValueError('a vertical cut needs a 3D model (domain size_z set)')
    axis, _ = _check_cut(cut)
    return (0.0, float(size_x if axis == 'y' else size_y), 0.0, float(size_z))


def _section_preview(shapes, expanded_selections, cut, extent, max_cells) -> np.ndarray:
    """int16 (max_cells, max_cells) material index image of a vertical cut over its extent: one painted line per run
    of z rows with equal cross-sections of every domain object."""
    axis, position = _check_cut(cut)
    u_centres, z_centres = preview_pixel_centers(extent, (max_cells, max_cells))
    x_centres, y_centres = _cut_line_centres(axis, position, u_centres)
    domain_names = [name for name, shape in shapes.items()   # array copies: in their array's key
                    if GEOMETRY_KINDS[shape.kind].entity_kind == 'domain' and not is_array_copy(name)]
    index_image = np.zeros((max_cells, max_cells), dtype=np.int16)
    for k_start, k_stop in cross_section_runs(domain_names, shapes, z_centres):
        line = paint_material_index(expanded_selections,
                                    domain_object_rasterizer(shapes, x_centres, y_centres, np, z_centres[k_start]),
                                    (x_centres.size, y_centres.size), np)
        index_image[:, k_start:k_stop] = line.reshape(-1, 1)
    return index_image
