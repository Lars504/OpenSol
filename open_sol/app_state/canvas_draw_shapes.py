"""CAD-style shape tools of the model canvas (browser draw palette; Qt not wired yet): the tool catalogue, the objects a
tool's points make, typed points, snap candidates and the snap pick (mirrored in web static/draw_tools.js).

Points arrive in metres with an `exact` flag each (snapped to an object or typed: kept as sent; else rounded by
canvas_edit.to_si at the screen pixel). `pixel` is one screen pixel in scene units, as in canvas_edit."""
import math
from dataclasses import dataclass, field

import numpy as np

from ..model.expressions import error_message
from ..model.geometry import GEOMETRY_KINDS, POLAR_CURVE_KIND, PRISM_KINDS, is_array_copy, polygon_corners
from .canvas_edit import EDIT_ERRORS, layer_params, snap_segment, to_si
from .canvas_transform import select_domain

ARC_STEP_DEGREES = 5.0        # sampled arcs (arc segments, sectors, slots at an angle): at most this per polygon edge
SPLINE_SAMPLES = 12           # smooth closed curve: polygon edges per span between two control points
SNAP_RADIUS_PX = 10.0         # object snap: candidates within this many screen pixels of the pointer
GRID_MIN_PX = 12.0            # grid snap: the finest 1-2-5 step at least this many screen pixels wide
SNAP_POINTS_MAX = 20000       # snap candidates sent per view (vertices, midpoints, centres)
DEFAULT_SIDES = 6             # regular polygon
SOLID_HEIGHT_FRACTION = 1.0 / 3.0   # box / cylinder without a shown layer: the middle third of the domain height
CLEAN_DIGITS = 12             # a length derived from exact points only: significant digits kept (float noise off)

# snap candidate kinds (GET /api/scene/snap_points `kinds`); the pick prefers lower codes at equal distance
SNAP_VERTEX, SNAP_CENTRE, SNAP_MIDPOINT, SNAP_DOMAIN = 0, 1, 2, 3
SNAP_KIND_NAMES = ('vertex / end point', 'centre', 'edge midpoint', 'domain corner / edge midpoint')

LENGTH, ANGLE, COUNT = 'length', 'angle', 'count'   # typed field units (length: the canvas unit; angle: degrees)


@dataclass(frozen=True)
class TypedField:
    key: str
    label: str
    unit: str = LENGTH
    tip: str = ''
    default: float | None = None   # options: None = automatic (the tip says what)


_FIELDS = {field_.key: field_ for field_ in (
    TypedField('x', 'x', tip='x of the point, from the lower-left corner of the simulated region.'),
    TypedField('y', 'y', tip='y of the point, from the lower-left corner of the simulated region.'),
    TypedField('width', 'Width', tip='Along x; negative goes left. Empty: follow the pointer.'),
    TypedField('height', 'Height', tip='Along y; negative goes down. Empty: follow the pointer.'),
    TypedField('length', 'Length', tip='Distance from the last point. Empty: follow the pointer.'),
    TypedField('angle', 'Angle', ANGLE, tip='Direction from the last point, counter-clockwise from +x. Empty: follow '
                                            'the pointer.'),
    TypedField('radius', 'Radius', tip='Distance from the centre. Empty: follow the pointer.'),
    TypedField('diameter', 'Diameter', tip='Empty: follow the pointer.'),
    TypedField('semi_a', 'First semi-axis', tip='Half the width. Empty: follow the pointer.'),
    TypedField('semi_b', 'Second semi-axis', tip='Half the height (across the first axis). Empty: follow the pointer.'),
    TypedField('end_angle', 'End angle', ANGLE, tip='Where the arc ends, counter-clockwise from +x. Empty: follow '
                                                    'the pointer.'),
    TypedField('offset', 'Width', tip='Distance from the first edge, to its left (negative: right). Empty: follow '
                                      'the pointer.'),
)}
_OPTIONS = {option.key: option for option in (
    TypedField('corner_radius', 'Corner radius', tip='Radius of the rounded corners. Empty: a quarter of the shorter '
                                                     'side.'),
    TypedField('slot_width', 'Slot width', tip='Width of the slot (the diameter of its round ends). Empty: a quarter '
                                               'of its length.'),
    TypedField('inner_radius', 'Inner radius', tip='Radius of the hole. Empty: half the outer radius.'),
    TypedField('sides', 'Sides', COUNT, tip='Number of corners, at least 3.', default=DEFAULT_SIDES),
    TypedField('z_bottom', 'Bottom z', tip='Height of the lower end. Empty: the shown layer\'s bottom, or the middle '
                                           'third of the domain height when all layers are shown.'),
    TypedField('z_top', 'Top z', tip='Height of the upper end. Empty: the shown layer\'s top, or the middle third of '
                                     'the domain height.'),
    TypedField('centre_z', 'Centre z', tip='Height of the centre. Empty: the middle of the shown layer, or of the '
                                           'domain.'),
    TypedField('plane_z', 'Plane z', tip='Height of the sheet. Empty: the middle of the shown layer, or of the '
                                         'domain.'),
)}

# typed-point rules of a stage (the k-th point, k >= 1): what the stage's fields mean
DELTA = 'delta'                 # width / height from the previous point
HALF_DELTA = 'half_delta'       # width / height of a shape centred on the first point
POLAR = 'polar'                 # length / angle from the previous point
POLAR_FIRST = 'polar_first'     # radius / diameter (and angle) from the first point
SEMI_AXES = 'semi_axes'         # semi-axes from the centre (first point)
ARC_END = 'arc_end'             # end angle about the first point at the radius of the second
NORMAL = 'normal'               # offset to the left of the edge first -> second point
_STAGE_RULES = {DELTA: ('width', 'height'), HALF_DELTA: ('width', 'height'), POLAR: ('length', 'angle'),
                SEMI_AXES: ('semi_a', 'semi_b'), ARC_END: ('end_angle',), NORMAL: ('offset',)}

DRAG, CLICKS, OPEN = 'drag', 'clicks', 'open'   # input kinds: two points (drag or two clicks), n clicks, any number
DOMAIN_TOOL = 'select_domain'   # the box tool that reframes the simulated region (canvas_transform.select_domain)


@dataclass(frozen=True)
class ShapeTool:
    name: str
    label: str
    group: str                 # palette group (one button per group, the variants in its menu)
    tip: str                   # tooltip: what it makes and how to use it
    input: str                 # DRAG | CLICKS | OPEN
    points: int                # points it needs (OPEN: the fewest for a valid shape)
    stages: tuple = ()         # (rule, fields) of points 2, 3, ... (point 1 is always typed as x, y)
    options: tuple = ()        # option keys (_OPTIONS)
    dimensions: tuple = (2, 3)
    arcs: bool = False         # OPEN tools: 'A' makes the next segment a three-point arc
    makes: tuple = ()          # geometry kinds it adds (their labels in the tooltip)


def _radius_stage(key):
    return (POLAR_FIRST, (key, 'angle'))


_TYPE_HINT = 'Tab or a number key types exact values; Esc cancels.'
_SNAP_HINT = 'Snaps to corners, centres and edge midpoints (Ctrl held: no snap).'
_APPROXIMATE = ' Curved edges are stored as many short straight edges (a polygon): the model has no arc edge.'

SHAPE_TOOLS = {tool.name: tool for tool in (
    # rectangles
    ShapeTool('rectangle', 'Rectangle (two corners)', 'rectangle',
              'Drag from one corner to the opposite one (or click both).', DRAG, 2,
              ((DELTA, ('width', 'height')),), makes=('rectangle',)),
    ShapeTool('rectangle_centre', 'Rectangle from centre', 'rectangle',
              'Drag from the centre out to a corner.', DRAG, 2, ((HALF_DELTA, ('width', 'height')),),
              makes=('rectangle',)),
    ShapeTool('rotated_rectangle', 'Rotated rectangle (three points)', 'rectangle',
              'Click the two ends of one edge, then a point that sets the width. An edge along x or y gives a plain '
              'rectangle, any other angle a four-corner polygon.', CLICKS, 3,
              ((POLAR, ('length', 'angle')), (NORMAL, ('offset',))), makes=('rectangle', 'polygon')),
    ShapeTool('rounded_rectangle', 'Rounded rectangle', 'rectangle',
              'Drag from one corner to the opposite one; set the corner radius with Tab.', DRAG, 2,
              ((DELTA, ('width', 'height')),), options=('corner_radius',), makes=('rounded_rectangle',)),
    ShapeTool('slot', 'Slot (stadium)', 'rectangle',
              'Drag from the centre of one round end to the other; set the width with Tab. Along x or y it is an exact '
              'rounded rectangle, at any other angle a polygon.' + _APPROXIMATE, DRAG, 2,
              ((POLAR, ('length', 'angle')),), options=('slot_width',), makes=('rounded_rectangle', 'polygon')),
    # circles
    ShapeTool('circle', 'Circle (centre, radius)', 'circle', 'Drag from the centre out to the edge.', DRAG, 2,
              (_radius_stage('radius'),), makes=('circle',)),
    ShapeTool('circle_diameter', 'Circle by diameter', 'circle',
              'Drag from one end of a diameter to the other.', DRAG, 2, (_radius_stage('diameter'),),
              makes=('circle',)),
    ShapeTool('circle_3pt', 'Circle through three points', 'circle',
              'Click three points on the edge.', CLICKS, 3,
              ((POLAR, ('length', 'angle')), (POLAR, ('length', 'angle'))), makes=('circle',)),
    ShapeTool('ring', 'Ring (annulus)', 'circle',
              'Drag from the centre out to the outer edge; set the inner radius with Tab. Adds two circles and their '
              'difference.', DRAG, 2, (_radius_stage('radius'),), options=('inner_radius',),
              makes=('circle', 'difference')),
    ShapeTool('sector', 'Sector (pie slice)', 'circle',
              'Click the centre, then the start of the arc (sets the radius), then its end; the arc runs '
              'counter-clockwise (Shift: clockwise).' + _APPROXIMATE, CLICKS, 3,
              (_radius_stage('radius'), (ARC_END, ('end_angle',))), makes=('polygon',)),
    # ellipses
    ShapeTool('ellipse', 'Ellipse (bounding box)', 'ellipse', 'Drag across the box the ellipse fills.', DRAG, 2,
              ((DELTA, ('width', 'height')),), makes=('ellipse',)),
    ShapeTool('ellipse_centre', 'Ellipse from centre', 'ellipse',
              'Drag from the centre out to a corner of its box.', DRAG, 2, ((SEMI_AXES, ('semi_a', 'semi_b')),),
              makes=('ellipse',)),
    ShapeTool('ellipse_axes', 'Rotated ellipse (axes)', 'ellipse',
              'Click the centre, the end of the first axis (sets its length and rotation), then a point that sets '
              'the second semi-axis.', CLICKS, 3, (_radius_stage('semi_a'), (NORMAL, ('semi_b',))),
              makes=('ellipse',)),
    # polygons
    ShapeTool('polygon', 'Polygon', 'polygon',
              'Click the corners; double click or Enter closes it. A switches the next edge to an arc through two '
              'more clicks (a point on the arc, then its end).' + _APPROXIMATE, OPEN, 3,
              ((POLAR, ('length', 'angle')),), arcs=True, makes=('polygon',)),
    ShapeTool('regular_polygon', 'Regular polygon', 'polygon',
              'Drag from the centre to a corner; set the number of sides with Tab.', DRAG, 2,
              (_radius_stage('radius'),), options=('sides',), makes=('polygon',)),
    ShapeTool('spline', 'Smooth closed curve', 'polygon',
              'Click points the curve passes through; double click or Enter closes it.' + _APPROXIMATE, OPEN, 3,
              ((POLAR, ('length', 'angle')),), makes=('polygon',)),
    # lines and points
    ShapeTool('line', 'Line segment', 'line',
              'Drag from start to end; lines within 10 degrees of x or y snap to them (Shift: free).', DRAG, 2,
              ((POLAR, ('length', 'angle')),), makes=('line',)),
    ShapeTool('polyline', 'Connected lines', 'line',
              'Click the corners; double click or Enter finishes. Adds one line segment per edge (lines are straight: '
              'no arcs); edges within 10 degrees of x or y snap to them (Shift: free).', OPEN, 2,
              ((POLAR, ('length', 'angle')),), makes=('line',)),
    ShapeTool('point', 'Point', 'point', 'Click where the point goes.', CLICKS, 1, makes=('point',)),
    # 3D solids and sheets (top view)
    ShapeTool('box', 'Box', 'solid',
              'Drag its footprint in the top view. Heights: the shown layer, else the middle third of the domain; '
              'set them with Tab or later in the settings.', DRAG, 2, ((DELTA, ('width', 'height')),),
              options=('z_bottom', 'z_top'), dimensions=(3,), makes=('box',)),
    ShapeTool('cylinder_z', 'Cylinder (z axis)', 'solid',
              'Drag from the axis out to the edge in the top view. Heights as for the box.', DRAG, 2,
              (_radius_stage('radius'),), options=('z_bottom', 'z_top'), dimensions=(3,), makes=('cylinder_z',)),
    ShapeTool('sphere', 'Sphere', 'solid',
              'Drag from the centre out to the edge in the top view; the centre sits mid-layer (or mid-domain).', DRAG,
              2, (_radius_stage('radius'),), options=('centre_z',), dimensions=(3,), makes=('sphere',)),
    ShapeTool('sheet', 'Sheet (rectangle)', 'solid',
              'Drag a horizontal zero-thickness sheet in the top view, at mid-layer (or mid-domain). Its type '
              '(conductor, resistive film, lumped port) is set in the settings.', DRAG, 2,
              ((DELTA, ('width', 'height')),), options=('plane_z',), dimensions=(3,), makes=('sheet',)),
    ShapeTool('sheet_polygon', 'Sheet (polygon)', 'solid',
              'Click the corners of a horizontal zero-thickness sheet; double click or Enter closes it. Edges must '
              'not cross.', OPEN, 3, ((POLAR, ('length', 'angle')),), options=('plane_z',), dimensions=(3,),
              makes=('sheet',)),
    # the simulated region (adds nothing: add_drawing reframes the model)
    ShapeTool(DOMAIN_TOOL, 'Select domain', 'domain',
              'Drag a box around the part to simulate. The box becomes the simulated region: every object moves so '
              'its lower-left corner is (0, 0), and the region takes its width and height (one undoable edit). '
              'Objects outside stay in the model but are not simulated.', DRAG, 2, ((DELTA, ('width', 'height')),)),
)}
GROUP_LABELS = {'rectangle': 'Rectangles and slots', 'circle': 'Circles, rings and sectors', 'ellipse': 'Ellipses',
                'polygon': 'Polygons and curves', 'line': 'Lines', 'point': 'Points', 'solid': 'Solids and sheets',
                'domain': 'Simulated region'}
LEFT_OUT = ('Open curves other than straight lines (arcs, splines): the model has line segments only.',
            'Arcs stored as arcs: arc edges, sectors and slots at an angle become polygons.',
            'Fillets / chamfers of existing corners and trimming: editing tools (cad-edit-tools).',
            'Prisms drawn in the side views: shapes are drawn in the Top view; set the extrusion axis in the settings.')


def tools_for(dimensions) -> list:
    """ShapeTools offered in a model of `dimensions` (2 or 3), catalogue order."""
    return [tool for tool in SHAPE_TOOLS.values() if dimensions in tool.dimensions]


def tool_tip(tool) -> str:
    """Tooltip of a shape tool: label, how to draw, the precision keys."""
    keys = _TYPE_HINT if tool.input != CLICKS or tool.points > 1 else 'Tab types the position.'
    if not tool.makes:
        return f'{tool.label}: {tool.tip}\n\n{keys} {_SNAP_HINT}'
    kinds = ', '.join(dict.fromkeys(GEOMETRY_KINDS[kind].label.lower() for kind in tool.makes))
    return f'{tool.label}: {tool.tip}\n\nAdds: {kinds}. {keys} {_SNAP_HINT}'


def tool_entry(tool) -> dict:
    """JSON entry of a shape tool for GET /api/scene/tools (the canvas tool fields plus the shape tool's)."""
    def typed(field_):
        return {'key': field_.key, 'label': field_.label, 'unit': field_.unit, 'tip': field_.tip,
                'default': field_.default}
    return {'shape': True, 'group': tool.group, 'group_label': GROUP_LABELS[tool.group], 'tip': tool_tip(tool),
            'input': tool.input, 'points': tool.points, 'arcs': tool.arcs,
            'stages': [[typed(_FIELDS['x']), typed(_FIELDS['y'])]]
                      + [[typed(_FIELDS[key]) for key in keys] for _rule, keys in tool.stages],
            'options': [typed(_OPTIONS[key]) for key in tool.options]}


def snap_settings() -> dict:
    """The pick constants the browser mirrors (snap_pick, grid_step)."""
    return {'radius_px': SNAP_RADIUS_PX, 'grid_min_px': GRID_MIN_PX, 'kinds': list(SNAP_KIND_NAMES)}


# ---- snapping ----
def snap_points(model):
    """(points (n, 2) float64 [m], kinds (n,) uint8) of the shown top view: object corners / ends / centres, edge
    midpoints, domain corners and edge midpoints; at most SNAP_POINTS_MAX (objects in spec order)."""
    points, kinds = [], []

    def add(x, y, kind):
        points.append((float(x), float(y)))
        kinds.append(kind)

    if model.size_x is None or model.view != 'xy':
        return np.zeros((0, 2)), np.zeros(0, dtype=np.uint8)
    width, height = model.plane_size()
    for x, y in ((0.0, 0.0), (width, 0.0), (width, height), (0.0, height)):
        add(x, y, SNAP_DOMAIN)
    for x, y in ((0.5 * width, 0.0), (width, 0.5 * height), (0.5 * width, height), (0.0, 0.5 * height)):
        add(x, y, SNAP_DOMAIN)
    add(0.5 * width, 0.5 * height, SNAP_DOMAIN)
    for name, shape in model.shapes.items():
        if len(points) >= SNAP_POINTS_MAX:
            break
        if is_array_copy(name) or name in model.hidden:
            continue
        values = shape.values
        if shape.kind in PRISM_KINDS and (values.get('axis') or 'z') != 'z':
            continue
        if shape.kind == 'sheet' and values.get('normal', 'z') != 'z':
            continue
        _shape_snaps(shape.kind, values, add)
    return np.array(points[:SNAP_POINTS_MAX], dtype=np.float64).reshape(-1, 2), np.array(
        kinds[:SNAP_POINTS_MAX], dtype=np.uint8)


def _corner_snaps(corners, add):
    for index, (x, y) in enumerate(corners):
        add(x, y, SNAP_VERTEX)
        x_next, y_next = corners[(index + 1) % len(corners)]
        add(0.5 * (x + x_next), 0.5 * (y + y_next), SNAP_MIDPOINT)


def _shape_snaps(kind, values, add):
    if kind in ('rectangle', 'rounded_rectangle', 'box') or (kind == 'sheet' and values.get('shape') == 'rectangle'):
        x0, x1 = sorted((values['x0'], values['x1']))
        y0, y1 = sorted((values['y0'], values['y1']))
        _corner_snaps(((x0, y0), (x1, y0), (x1, y1), (x0, y1)), add)
        add(0.5 * (x0 + x1), 0.5 * (y0 + y1), SNAP_CENTRE)
    elif kind in ('circle', 'cylinder_z', 'sphere'):
        cx, cy, radius = values['cx'], values['cy'], values['r']
        add(cx, cy, SNAP_CENTRE)
        for x, y in ((cx + radius, cy), (cx, cy + radius), (cx - radius, cy), (cx, cy - radius)):
            add(x, y, SNAP_VERTEX)   # quadrant points
    elif kind == 'ellipse':
        cx, cy, angle = values['cx'], values['cy'], math.radians(values.get('angle') or 0.0)
        add(cx, cy, SNAP_CENTRE)
        cos, sin = math.cos(angle), math.sin(angle)
        for u, v in ((values['a'], 0.0), (0.0, values['b']), (-values['a'], 0.0), (0.0, -values['b'])):
            add(cx + u * cos - v * sin, cy + u * sin + v * cos, SNAP_VERTEX)
    elif kind == POLAR_CURVE_KIND:
        add(values['cx'], values['cy'], SNAP_CENTRE)
    elif kind == 'polygon' or (kind == 'sheet' and values.get('shape') == 'polygon'):
        corners = [(float(x), float(y)) for x, y in polygon_corners(values)]
        _corner_snaps(corners, add)
        add(sum(x for x, _ in corners) / len(corners), sum(y for _, y in corners) / len(corners), SNAP_CENTRE)
    elif kind == 'line':
        add(values['x0'], values['y0'], SNAP_VERTEX)
        add(values['x1'], values['y1'], SNAP_VERTEX)
        add(0.5 * (values['x0'] + values['x1']), 0.5 * (values['y0'] + values['y1']), SNAP_MIDPOINT)
    elif kind == 'point':
        add(values['x'], values['y'], SNAP_VERTEX)


def grid_step(metres_per_pixel) -> float:
    """Grid snap step [m]: the smallest 1, 2, 5 x 10^k at least GRID_MIN_PX screen pixels wide."""
    if not (math.isfinite(metres_per_pixel) and metres_per_pixel > 0):
        raise ValueError(f'metres per pixel must be > 0, got {metres_per_pixel!r}')
    wanted = GRID_MIN_PX * metres_per_pixel
    exponent = math.floor(math.log10(wanted))
    for mantissa in (1.0, 2.0, 5.0, 10.0):
        step = mantissa * 10.0 ** exponent
        if step >= wanted * (1.0 - 1e-12):
            return step
    raise AssertionError('unreachable: 10 x 10^floor(log10 w) >= w')


def snap_pick(pointer, candidates, kinds, metres_per_pixel, objects=True, grid=False):
    """(point [m], exact, kind code or None) the pointer snaps to: the nearest object candidate within SNAP_RADIUS_PX
    (lower kind codes win within half a pixel), else the nearest grid node when `grid`, else the pointer (not exact).
    metres_per_pixel: the larger axis'. Mirrored by draw_tools.js `snapPick`."""
    x, y = float(pointer[0]), float(pointer[1])
    if objects and len(candidates):
        distance = np.hypot(candidates[:, 0] - x, candidates[:, 1] - y) / metres_per_pixel
        score = distance + 0.5 * np.asarray(kinds, dtype=np.float64) / len(SNAP_KIND_NAMES)
        best = int(np.argmin(score))
        if distance[best] <= SNAP_RADIUS_PX:
            return (float(candidates[best, 0]), float(candidates[best, 1])), True, int(kinds[best])
    if grid:
        step = grid_step(metres_per_pixel)
        return (round(x / step) * step, round(y / step) * step), False, None
    return (x, y), False, None


# ---- drawn points ----
class _Points:
    """The drawn points [m] with their rounding: exact ones as sent, the others by to_si at the screen pixel."""

    def __init__(self, model, points, exact, pixel):
        self.model, self.pixel = model, pixel
        self.raw = [(float(x), float(y)) for x, y in points]
        self.exact = [bool(flag) for flag in exact] if exact is not None else [False] * len(self.raw)
        if len(self.exact) != len(self.raw):
            raise ValueError(f'{len(self.exact)} exact flags for {len(self.raw)} points')

    def coordinate(self, index, axis_index, axis=None):
        value = self.raw[index][axis_index]
        return value if self.exact[index] else self.si(value, axis)

    def point(self, index, axes=('x', 'y')):
        return [self.coordinate(index, 0, axes[0]), self.coordinate(index, 1, axes[1])]

    def si(self, metres, axis=None):
        """Metres rounded by to_si (scene units in, metres out)."""
        return to_si(self.model, metres / self.model.scale, self.pixel, axis)

    def derived(self, value, indices, axis=None):
        """A length / position computed from points `indices`: cleaned when all are exact, else to_si-rounded."""
        if all(self.exact[index] for index in indices):
            return float(f'{value:.{CLEAN_DIGITS}g}') + 0.0
        return self.si(value, axis)


def _distance(a, b):
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _arc_samples(start, through, end):
    """Points after `start` up to `end` [m] along the circle through the three points (a straight edge when they are
    on one line), at most ARC_STEP_DEGREES apart."""
    centre = _circumcentre(start, through, end)
    if centre is None:
        return [end]
    cx, cy = centre
    angle_start = math.atan2(start[1] - cy, start[0] - cx)
    angle_through = math.atan2(through[1] - cy, through[0] - cx)
    angle_end = math.atan2(end[1] - cy, end[0] - cx)
    sweep = (angle_end - angle_start) % (2.0 * math.pi)            # counter-clockwise
    if (angle_through - angle_start) % (2.0 * math.pi) > sweep:    # the through point lies on the clockwise arc
        sweep -= 2.0 * math.pi
    radius = _distance(centre, start)
    count = max(2, math.ceil(abs(math.degrees(sweep)) / ARC_STEP_DEGREES))
    samples = [(cx + radius * math.cos(angle_start + sweep * k / count), cy + radius * math.sin(angle_start + sweep * k
                                                                                                   / count))
               for k in range(1, count)]
    return samples + [end]


def _circumcentre(a, b, c):
    """Centre of the circle through three points, None when they are (nearly) on one line."""
    d = 2.0 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
    span = max(_distance(a, b), _distance(b, c), _distance(a, c))
    if span == 0.0 or abs(d) <= 1e-12 * span * span:
        return None
    a2, b2, c2 = a[0] ** 2 + a[1] ** 2, b[0] ** 2 + b[1] ** 2, c[0] ** 2 + c[1] ** 2
    return ((a2 * (b[1] - c[1]) + b2 * (c[1] - a[1]) + c2 * (a[1] - b[1])) / d,
            (a2 * (c[0] - b[0]) + b2 * (a[0] - c[0]) + c2 * (b[0] - a[0])) / d)


def _outline(pts, via, closed):
    """[(point [m], exact, kept)] of an OPEN tool's clicks with its arc segments sampled (via[k]: point k is an arc's
    through point); `kept` marks drawn vertices (rounded as clicked), the rest are arc samples."""
    vertices = []
    count = len(pts.raw)
    index = 0
    while index < count:
        if via[index]:
            start = vertices[-1][0] if vertices else None
            end_index = index + 1 if index + 1 < count else (0 if closed else None)
            if start is None or end_index is None:   # a dangling through point (preview): drawn as a vertex
                vertices.append((pts.point(index), pts.exact[index], True))
                index += 1
                continue
            end = pts.point(end_index)
            samples = _arc_samples(start, pts.point(index), end)
            vertices.extend((sample, False, False) for sample in samples[:-1])
            if end_index != 0:
                vertices.append((end, pts.exact[end_index], True))
            index += 2
            continue
        vertices.append((pts.point(index), pts.exact[index], True))
        index += 1
    return vertices


def _round_outline(pts, vertices):
    """Polygon vertices [m]: arc samples rounded by to_si (x / y nudged off cell centres), consecutive repeats and a
    closing copy of the first dropped."""
    points = []
    for (x, y), exact, kept in vertices:
        point = [x, y] if (exact or kept) else [pts.si(x, 'x'), pts.si(y, 'y')]
        if not points or point != points[-1]:
            points.append(point)
    if len(points) > 1 and points[0] == points[-1]:
        points.pop()
    return points


def _axis_snapped(pts, free):
    """Line / connected lines: each non-exact point snapped to horizontal / vertical from the one before (Shift
    `free`: unsnapped); exact (snapped / typed) points stay."""
    adjusted = list(pts.raw)
    if not free:
        for index in range(1, len(adjusted)):
            if not pts.exact[index]:
                adjusted[index] = tuple(snap_segment(adjusted[index - 1], adjusted[index]))
    return adjusted


@dataclass
class Drawing:
    """What a shape tool's points make: objects [(kind, params [m])] (a composite names earlier objects '#<index>'),
    preview polylines [m], valid, a refusal message and readout values (metres / degrees, keyed by field)."""
    objects: list
    preview: list
    valid: bool = True
    message: str = ''
    values: dict = field(default_factory=dict)


def _invalid(preview, message, values=None):
    return Drawing([], preview, False, message, values or {})


def drawing(model, tool_name, points, exact=None, via=None, options=None, pixel=1e-3, free=False, closing=False):
    """Drawing of shape tool `tool_name` from its points [m] (the last may be the pointer); `closing`: an OPEN tool
    finished (double click / Enter). Raises ValueError for an unknown tool or malformed input."""
    tool = SHAPE_TOOLS.get(tool_name)
    if tool is None:
        raise ValueError(f'unknown shape tool {tool_name!r}; valid: {", ".join(SHAPE_TOOLS)}')
    options = dict(options or {})
    unknown = sorted(set(options) - set(tool.options))
    if unknown:
        raise ValueError(f'{tool_name}: unknown options {unknown}; valid: {", ".join(tool.options) or "none"}')
    pts = _Points(model, points, exact, pixel)
    via = [bool(flag) for flag in via] if via is not None else [False] * len(pts.raw)
    if len(via) != len(pts.raw):
        raise ValueError(f'{len(via)} arc flags for {len(pts.raw)} points')
    if any(via) and not tool.arcs:
        raise ValueError(f'{tool_name} has no arc segments')
    if not pts.raw:
        return _invalid([], '')
    builder = _BUILDERS[tool.name]
    return builder(model, pts, via, options, free, closing)


def _option(options, key, low=0.0):
    value = options.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{_OPTIONS[key].label} must be a finite number, got {value!r}')
    if value <= low:
        raise ValueError(f'{_OPTIONS[key].label} must be greater than {low:g}, got {value:g}')
    return float(value)


def _box_drawing(pts, centred=False):
    """(x0, y0, x1, y1) [m] of two drag points (corners, or centre + corner), the preview, width / height values."""
    if centred:
        (cx, cy), (x, y) = pts.raw[0], pts.raw[1]
        half_x, half_y = abs(x - cx), abs(y - cy)
        x0, x1, y0, y1 = cx - half_x, cx + half_x, cy - half_y, cy + half_y
        edges = (pts.derived(x0, (0, 1), 'x'), pts.derived(y0, (0, 1), 'y'), pts.derived(x1, (0, 1), 'x'),
                 pts.derived(y1, (0, 1), 'y'))
        values = {'width': 2.0 * half_x, 'height': 2.0 * half_y}
    else:
        (xa, ya), (xb, yb) = pts.point(0), pts.point(1)
        x0, x1 = sorted((xa, xb))
        y0, y1 = sorted((ya, yb))
        edges = (x0, y0, x1, y1)
        values = {'width': pts.raw[1][0] - pts.raw[0][0], 'height': pts.raw[1][1] - pts.raw[0][1]}
    x0, y0, x1, y1 = edges
    preview = [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]
    return edges, preview, values


def _rectangle_like(kind):
    def build(model, pts, via, options, free, closing):
        if len(pts.raw) < 2:
            return _invalid([], '')
        (x0, y0, x1, y1), preview, values = _box_drawing(pts, centred=kind == 'rectangle_centre')
        if x0 == x1 or y0 == y1:
            return _invalid(preview, 'The rectangle has zero width or height.', values)
        params = {'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1}
        if kind == 'rounded_rectangle':
            typed_radius = options.get('corner_radius')
            if typed_radius is not None and (isinstance(typed_radius, bool) or not isinstance(typed_radius, (int, float))
                                             or not math.isfinite(typed_radius) or typed_radius < 0.0):
                raise ValueError(f'Corner radius must be a number >= 0, got {typed_radius!r}')
            shorter = min(x1 - x0, y1 - y0)
            radius = pts.derived(0.25 * shorter, (0, 1)) if typed_radius is None else float(typed_radius)
            if radius > 0.5 * shorter:
                return _invalid(preview, 'The corner radius is more than half the shorter side '
                                         f'({_length_text(model, 0.5 * shorter)}).', values)
            params['r'] = radius
            preview = [_rounded_preview(x0, y0, x1, y1, params['r'])]
            return Drawing([('rounded_rectangle', params)], preview, values=values)
        return Drawing([('rectangle', params)], preview, values=values)
    return build


def _length_text(model, metres):
    return f'{metres / model.scale:.4g} {model.unit}'


def _rounded_preview(x0, y0, x1, y1, radius):
    outline = []
    for cx, cy, start in ((x1 - radius, y0 + radius, -0.5 * math.pi), (x1 - radius, y1 - radius, 0.0),
                          (x0 + radius, y1 - radius, 0.5 * math.pi), (x0 + radius, y0 + radius, math.pi)):
        outline.extend([cx + radius * math.cos(start + 0.5 * math.pi * k / 8),
                        cy + radius * math.sin(start + 0.5 * math.pi * k / 8)] for k in range(9))
    return outline + [outline[0]]


def _circle_preview(cx, cy, radius, count=96):
    return [[cx + radius * math.cos(2.0 * math.pi * k / count), cy + radius * math.sin(2.0 * math.pi * k / count)]
            for k in range(count + 1)]


def _build_rotated_rectangle(model, pts, via, options, free, closing):
    if len(pts.raw) < 2:
        return _invalid([], '')
    a, b = pts.point(0), pts.point(1)
    values = {'length': _distance(pts.raw[0], pts.raw[1]),
              'angle': math.degrees(math.atan2(pts.raw[1][1] - pts.raw[0][1], pts.raw[1][0] - pts.raw[0][0]))}
    if len(pts.raw) < 3:
        return _invalid([[a, b]], '', values)
    length = _distance(a, b)
    if length == 0.0:
        return _invalid([[a, b]], 'The first edge has zero length.', values)
    normal = (-(b[1] - a[1]) / length, (b[0] - a[0]) / length)
    offset = (pts.raw[2][0] - b[0]) * normal[0] + (pts.raw[2][1] - b[1]) * normal[1]
    values['offset'] = offset
    corners = [a, b, [b[0] + offset * normal[0], b[1] + offset * normal[1]],
               [a[0] + offset * normal[0], a[1] + offset * normal[1]]]
    preview = [corners + [corners[0]]]
    if a[0] == b[0] or a[1] == b[1]:   # an edge along x or y: an exact rectangle
        xs = sorted((a[0], b[0], corners[2][0]))
        ys = sorted((a[1], b[1], corners[2][1]))
        params = {'x0': xs[0] if a[1] == b[1] else pts.derived(xs[0], (0, 1, 2), 'x'),
                  'x1': xs[-1] if a[1] == b[1] else pts.derived(xs[-1], (0, 1, 2), 'x'),
                  'y0': ys[0] if a[0] == b[0] else pts.derived(ys[0], (0, 1, 2), 'y'),
                  'y1': ys[-1] if a[0] == b[0] else pts.derived(ys[-1], (0, 1, 2), 'y')}
        if params['x0'] == params['x1'] or params['y0'] == params['y1']:
            return _invalid(preview, 'The rectangle has zero width.', values)
        return Drawing([('rectangle', params)], preview, values=values)
    rounded = [a, b] + [[pts.derived(x, (0, 1, 2), 'x'), pts.derived(y, (0, 1, 2), 'y')] for x, y in corners[2:]]
    if rounded[2] == b:
        return _invalid(preview, 'The rectangle has zero width.', values)
    return Drawing([('polygon', {'points': rounded})], preview, values=values)


def _build_slot(model, pts, via, options, free, closing):
    if len(pts.raw) < 2:
        return _invalid([], '')
    a, b = pts.point(0, axes=(None, None)), pts.point(1, axes=(None, None))   # end centres: the edges are rounded
    length = _distance(a, b)
    values = {'length': _distance(pts.raw[0], pts.raw[1]),
              'angle': math.degrees(math.atan2(pts.raw[1][1] - pts.raw[0][1], pts.raw[1][0] - pts.raw[0][0]))}
    if length == 0.0:
        return _invalid([[a, b]], 'The slot has zero length.', values)
    width = _option(options, 'slot_width')
    radius = 0.5 * (0.25 * length if width is None else width)
    if width is None:
        radius = pts.derived(radius, (0, 1))
    angle = math.atan2(b[1] - a[1], b[0] - a[0])
    outline = []
    for (cx, cy), start in ((b, angle - 0.5 * math.pi), (a, angle + 0.5 * math.pi)):
        count = math.ceil(180.0 / ARC_STEP_DEGREES)
        outline.extend((cx + radius * math.cos(start + math.pi * k / count),
                        cy + radius * math.sin(start + math.pi * k / count)) for k in range(count + 1))
    preview = [[list(point) for point in outline] + [list(outline[0])]]
    if a[0] == b[0] or a[1] == b[1]:   # along x or y: an exact stadium (r = half the width)
        params = {'x0': pts.derived(min(a[0], b[0]) - radius, (0, 1), 'x'),
                  'x1': pts.derived(max(a[0], b[0]) + radius, (0, 1), 'x'),
                  'y0': pts.derived(min(a[1], b[1]) - radius, (0, 1), 'y'),
                  'y1': pts.derived(max(a[1], b[1]) + radius, (0, 1), 'y')}
        params['r'] = min(radius, 0.5 * min(params['x1'] - params['x0'], params['y1'] - params['y0']))
        return Drawing([('rounded_rectangle', params)], preview, values=values)
    vertices = _round_outline(pts, [(point, False, False) for point in outline])
    return Drawing([('polygon', {'points': vertices})], preview, values=values)


def _circle_like(kind):
    def build(model, pts, via, options, free, closing):
        if len(pts.raw) < 2:
            return _invalid([], '')
        first, second = pts.raw[0], pts.raw[1]
        span = _distance(first, second)
        values = {'angle': math.degrees(math.atan2(second[1] - first[1], second[0] - first[0]))}
        if kind == 'circle_diameter':
            centre = [pts.derived(0.5 * (first[0] + second[0]), (0, 1)),
                      pts.derived(0.5 * (first[1] + second[1]), (0, 1))]
            radius = pts.derived(0.5 * span, (0, 1))
            values['diameter'] = span
        else:
            centre = pts.point(0, axes=(None, None))   # centres are not edges: no cell-centre nudge (drawn_shape)
            radius = pts.derived(span, (0, 1))
            values['radius'] = span
        preview = [_circle_preview(centre[0], centre[1], radius)]
        if not radius > 0.0:
            return _invalid(preview, 'The radius is zero.', values)
        params = {'cx': centre[0], 'cy': centre[1], 'r': radius}
        if kind == 'ring':
            inner = _option(options, 'inner_radius')
            inner = pts.derived(0.5 * radius, (0, 1)) if inner is None else inner
            preview.append(_circle_preview(centre[0], centre[1], inner))
            if inner >= radius:
                return _invalid(preview, 'The inner radius must be smaller than the outer one.', values)
            return Drawing([('circle', params), ('circle', {**params, 'r': inner}),
                            ('difference', {'base': '#0', 'subtract': ['#1']})], preview, values=values)
        if kind == 'regular_polygon':
            sides = DEFAULT_SIDES if options.get('sides') is None else options['sides']
            if isinstance(sides, bool) or not isinstance(sides, (int, float)) or sides != int(sides) or sides < 3:
                raise ValueError(f'Sides must be a whole number of at least 3, got {sides!r}')
            start = math.atan2(second[1] - first[1], second[0] - first[0])
            corners = [(centre[0] + radius * math.cos(start + 2.0 * math.pi * k / int(sides)),
                        centre[1] + radius * math.sin(start + 2.0 * math.pi * k / int(sides))) for k in range(int(sides))]
            vertices = [pts.point(1) if index == 0 else [pts.si(x, 'x'), pts.si(y, 'y')]
                        for index, (x, y) in enumerate(corners)]
            return Drawing([('polygon', {'points': vertices})], [vertices + [vertices[0]]], values=values)
        if kind in ('cylinder_z', 'sphere'):
            return _solid(model, kind, params, options, preview, values)
        return Drawing([('circle', params)], preview, values=values)
    return build


def _build_circle_3pt(model, pts, via, options, free, closing):
    if len(pts.raw) < 3:
        return _invalid([[list(point) for point in pts.raw]] if len(pts.raw) > 1 else [], '')
    centre = _circumcentre(*pts.raw[:3])
    if centre is None:
        return _invalid([[list(point) for point in pts.raw]], 'The three points are on one line.')
    radius = pts.derived(_distance(centre, pts.raw[0]), (0, 1, 2))
    params = {'cx': pts.derived(centre[0], (0, 1, 2)), 'cy': pts.derived(centre[1], (0, 1, 2)), 'r': radius}
    return Drawing([('circle', params)], [_circle_preview(params['cx'], params['cy'], radius)],
                   values={'radius': radius})


def _build_sector(model, pts, via, options, free, closing):
    if len(pts.raw) < 2:
        return _invalid([], '')
    centre, start_point = pts.point(0), pts.raw[1]
    radius = _distance(pts.raw[0], start_point)
    angle_start = math.atan2(start_point[1] - pts.raw[0][1], start_point[0] - pts.raw[0][0])
    values = {'radius': radius, 'angle': math.degrees(angle_start)}
    if len(pts.raw) < 3:
        return _invalid([[centre, list(start_point)], _circle_preview(centre[0], centre[1], radius)], '', values)
    end_point = pts.raw[2]
    angle_end = math.atan2(end_point[1] - pts.raw[0][1], end_point[0] - pts.raw[0][0])
    values['end_angle'] = math.degrees(angle_end)
    sweep = (angle_end - angle_start) % (2.0 * math.pi)
    if free:   # Shift: clockwise
        sweep -= 2.0 * math.pi
    if radius == 0.0 or abs(sweep) < 1e-9:
        return _invalid([[centre, list(start_point)]], 'The sector has no area.', values)
    count = max(2, math.ceil(abs(math.degrees(sweep)) / ARC_STEP_DEGREES))
    arc = [(pts.raw[0][0] + radius * math.cos(angle_start + sweep * k / count),
            pts.raw[0][1] + radius * math.sin(angle_start + sweep * k / count)) for k in range(count + 1)]
    vertices = _round_outline(pts, [(centre, pts.exact[0], True), (pts.point(1), pts.exact[1], True)]
                              + [(point, False, False) for point in arc[1:]])
    return Drawing([('polygon', {'points': vertices})], [vertices + [vertices[0]]], values=values)


def _build_ellipse(model, pts, via, options, free, closing):
    if len(pts.raw) < 2:
        return _invalid([], '')
    (xa, ya), (xb, yb) = pts.raw[0], pts.raw[1]
    centre = [pts.derived(0.5 * (xa + xb), (0, 1)), pts.derived(0.5 * (ya + yb), (0, 1))]
    semi_a, semi_b = pts.derived(0.5 * abs(xb - xa), (0, 1)), pts.derived(0.5 * abs(yb - ya), (0, 1))
    values = {'width': xb - xa, 'height': yb - ya}
    return _ellipse(centre, semi_a, semi_b, 0.0, values)


def _build_ellipse_centre(model, pts, via, options, free, closing):
    if len(pts.raw) < 2:
        return _invalid([], '')
    (cx, cy), (x, y) = pts.raw[0], pts.raw[1]
    values = {'semi_a': abs(x - cx), 'semi_b': abs(y - cy)}
    return _ellipse(pts.point(0, axes=(None, None)), pts.derived(abs(x - cx), (0, 1)),
                    pts.derived(abs(y - cy), (0, 1)), 0.0, values)


def _build_ellipse_axes(model, pts, via, options, free, closing):
    if len(pts.raw) < 2:
        return _invalid([], '')
    centre, axis_end = pts.raw[0], pts.raw[1]
    semi_a = _distance(centre, axis_end)
    angle = math.atan2(axis_end[1] - centre[1], axis_end[0] - centre[0])
    values = {'semi_a': semi_a, 'angle': math.degrees(angle)}
    if len(pts.raw) < 3:
        return _invalid([[list(centre), list(axis_end)]], '', values)
    semi_b = abs(-(pts.raw[2][0] - centre[0]) * math.sin(angle) + (pts.raw[2][1] - centre[1]) * math.cos(angle))
    values['semi_b'] = semi_b
    angle_degrees = round(math.degrees(angle), 3) + 0.0 if not all(pts.exact[:2]) else float(
        f'{math.degrees(angle):.{CLEAN_DIGITS}g}') + 0.0
    return _ellipse(pts.point(0, axes=(None, None)), pts.derived(semi_a, (0, 1)), pts.derived(semi_b, (0, 1, 2)),
                    angle_degrees, values)


def _ellipse(centre, semi_a, semi_b, angle_degrees, values):
    angle = math.radians(angle_degrees)
    preview = [[[centre[0] + semi_a * math.cos(t) * math.cos(angle) - semi_b * math.sin(t) * math.sin(angle),
                 centre[1] + semi_a * math.cos(t) * math.sin(angle) + semi_b * math.sin(t) * math.cos(angle)]
                for t in np.linspace(0.0, 2.0 * math.pi, 97)]]
    if not (semi_a > 0.0 and semi_b > 0.0):
        return _invalid(preview, 'A semi-axis is zero.', values)
    return Drawing([('ellipse', {'cx': centre[0], 'cy': centre[1], 'a': semi_a, 'b': semi_b,
                                 'angle': angle_degrees})], preview, values=values)


def _segment_values(pts):
    if len(pts.raw) < 2:
        return {}
    (xa, ya), (xb, yb) = pts.raw[-2], pts.raw[-1]
    return {'length': math.hypot(xb - xa, yb - ya), 'angle': math.degrees(math.atan2(yb - ya, xb - xa))}


def _build_polygon_like(kind):
    def build(model, pts, via, options, free, closing):
        values = _segment_values(pts)
        if kind == 'spline':
            vertices = _spline(pts) if len(pts.raw) >= 3 else [pts.point(index) for index in range(len(pts.raw))]
        else:
            vertices = _round_outline(pts, _outline(pts, via, closed=True))
        preview = [vertices + ([vertices[0]] if len(vertices) > 2 else [])]
        if len(vertices) < 3:
            return _invalid(preview, 'A polygon needs at least 3 distinct corners.' if closing else '', values)
        if kind == 'sheet_polygon':
            return _sheet(model, {'shape': 'polygon', 'points': vertices}, options, preview, values)
        return Drawing([('polygon', {'points': vertices})], preview, values=values)
    return build


def _spline(pts):
    """Closed centripetal Catmull-Rom curve through the drawn points, SPLINE_SAMPLES edges per span; the drawn points
    stay vertices (rounded as clicked), the samples between are to_si-rounded."""
    controls = [pts.point(index) for index in range(len(pts.raw))]
    count = len(controls)
    vertices = []
    for index in range(count):
        p0, p1, p2, p3 = (controls[(index + offset) % count] for offset in (-1, 0, 1, 2))
        vertices.append((p1, True, True))
        for step in range(1, SPLINE_SAMPLES):
            vertices.append((_catmull_rom(p0, p1, p2, p3, step / SPLINE_SAMPLES), False, False))
    return _round_outline(pts, vertices)


def _catmull_rom(p0, p1, p2, p3, t):
    """Centripetal Catmull-Rom point between p1 and p2 at t in (0, 1) (Barry-Goldman pyramid)."""
    def knot(previous, a, b):
        return previous + max(_distance(a, b), 1e-300) ** 0.5
    t0 = 0.0
    t1 = knot(t0, p0, p1)
    t2 = knot(t1, p1, p2)
    t3 = knot(t2, p2, p3)
    s = t1 + t * (t2 - t1)

    def lerp(a, b, ta, tb):
        weight = (s - ta) / (tb - ta)
        return (a[0] + weight * (b[0] - a[0]), a[1] + weight * (b[1] - a[1]))
    a1, a2, a3 = lerp(p0, p1, t0, t1), lerp(p1, p2, t1, t2), lerp(p2, p3, t2, t3)
    b1, b2 = lerp(a1, a2, t0, t2), lerp(a2, a3, t1, t3)
    return lerp(b1, b2, t1, t2)


def _build_line(model, pts, via, options, free, closing):
    if len(pts.raw) < 2:
        return _invalid([], '')
    adjusted = _axis_snapped(pts, free)
    start, end = pts.point(0, axes=(None, None)), [adjusted[1][0] if pts.exact[1] else pts.si(adjusted[1][0]),
                                adjusted[1][1] if pts.exact[1] else pts.si(adjusted[1][1])]
    values = _segment_values(pts)
    if start == end:
        return _invalid([[start, end]], 'The line has zero length.', values)
    return Drawing([('line', {'x0': start[0], 'y0': start[1], 'x1': end[0], 'y1': end[1]})], [[start, end]],
                   values=values)


def _build_polyline(model, pts, via, options, free, closing):
    adjusted = _axis_snapped(pts, free)
    corners = [list(point) if pts.exact[index] else [pts.si(point[0]), pts.si(point[1])]
               for index, point in enumerate(adjusted)]
    objects = [('line', {'x0': a[0], 'y0': a[1], 'x1': b[0], 'y1': b[1]}) for a, b in zip(corners, corners[1:])
               if a != b]
    values = _segment_values(pts)
    if not objects:
        return _invalid([corners], 'Connected lines need at least one edge of non-zero length.' if closing else '',
                        values)
    return Drawing(objects, [corners], values=values)


def _build_point(model, pts, via, options, free, closing):
    x, y = pts.point(0, axes=(None, None))
    return Drawing([('point', {'x': x, 'y': y})], [[[x, y]]])


def _heights(model, options, bottom_key='z_bottom', top_key='z_top'):
    """(z0, z1) [m] of a drawn box / cylinder: the typed ones, else the shown layer's, else the middle third."""
    if model.size_z is None:
        raise ValueError('boxes, cylinders, spheres and sheets need a 3D model')
    if model.layer is not None:
        low, high = float(model.layer[0]), float(model.layer[1])
    else:
        low = 0.5 * (1.0 - SOLID_HEIGHT_FRACTION) * model.size_z
        high = low + SOLID_HEIGHT_FRACTION * model.size_z
    z_bottom, z_top = options.get(bottom_key), options.get(top_key)
    low = float(z_bottom) if z_bottom is not None else low
    high = float(z_top) if z_top is not None else high
    if not high > low:
        raise ValueError(f'the top z ({high:g} m) must be above the bottom z ({low:g} m)')
    return low, high


def _middle_z(model, options, key):
    if model.size_z is None:
        raise ValueError('spheres and sheets need a 3D model')
    if options.get(key) is not None:
        return float(options[key])
    return float(model.layer_z) if model.layer is not None else 0.5 * model.size_z


def _solid(model, kind, params, options, preview, values):
    try:
        if kind == 'sphere':
            return Drawing([('sphere', {**params, 'cz': _middle_z(model, options, 'centre_z')})], preview,
                           values=values)
        z0, z1 = _heights(model, options)
    except ValueError as exc:
        return _invalid(preview, str(exc)[0].upper() + str(exc)[1:] + '.', values)
    return Drawing([(kind, {**params, 'z0': z0, 'z1': z1})], preview, values=values)


def _build_box(model, pts, via, options, free, closing):
    if len(pts.raw) < 2:
        return _invalid([], '')
    (x0, y0, x1, y1), preview, values = _box_drawing(pts)
    if x0 == x1 or y0 == y1:
        return _invalid(preview, 'The footprint has zero width or height.', values)
    return _solid(model, 'box', {'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1}, options, preview, values)


def _build_sheet(model, pts, via, options, free, closing):
    if len(pts.raw) < 2:
        return _invalid([], '')
    (x0, y0, x1, y1), preview, values = _box_drawing(pts)
    if x0 == x1 or y0 == y1:
        return _invalid(preview, 'The sheet has zero width or height.', values)
    return _sheet(model, {'shape': 'rectangle', 'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1}, options, preview, values)


def _sheet(model, params, options, preview, values):
    try:
        position = _middle_z(model, options, 'plane_z')
    except ValueError as exc:
        return _invalid(preview, str(exc)[0].upper() + str(exc)[1:] + '.', values)
    return Drawing([('sheet', {'normal': 'z', 'position': position, **params})], preview, values=values)


def _build_domain_window(model, pts, via, options, free, closing):
    """The box of Select domain: Drawing objects [('domain', {x0, y0, x1, y1})] (no geometry kind: add_drawing hands
    it to canvas_transform.select_domain)."""
    if len(pts.raw) < 2:
        return _invalid([], '')
    (x0, y0, x1, y1), preview, values = _box_drawing(pts)
    if x0 == x1 or y0 == y1:
        return _invalid(preview, 'The region has zero width or height.', values)
    if model.domain_map is not None:
        return _invalid(preview, 'A polar or spherical domain is not a box: set its sizes in the Geometry settings.',
                        values)
    return Drawing([('domain', {'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1})], preview, values=values)


_BUILDERS = {
    DOMAIN_TOOL: _build_domain_window,
    'rectangle': _rectangle_like('rectangle'), 'rectangle_centre': _rectangle_like('rectangle_centre'),
    'rotated_rectangle': _build_rotated_rectangle, 'rounded_rectangle': _rectangle_like('rounded_rectangle'),
    'slot': _build_slot, 'circle': _circle_like('circle'), 'circle_diameter': _circle_like('circle_diameter'),
    'circle_3pt': _build_circle_3pt, 'ring': _circle_like('ring'), 'sector': _build_sector,
    'ellipse': _build_ellipse, 'ellipse_centre': _build_ellipse_centre, 'ellipse_axes': _build_ellipse_axes,
    'polygon': _build_polygon_like('polygon'), 'regular_polygon': _circle_like('regular_polygon'),
    'spline': _build_polygon_like('spline'), 'line': _build_line, 'polyline': _build_polyline,
    'point': _build_point, 'box': _build_box, 'cylinder_z': _circle_like('cylinder_z'),
    'sphere': _circle_like('sphere'), 'sheet': _build_sheet, 'sheet_polygon': _build_polygon_like('sheet_polygon'),
}
if set(_BUILDERS) != set(SHAPE_TOOLS):
    raise RuntimeError(f'shape tools without a builder: {sorted(set(SHAPE_TOOLS) ^ set(_BUILDERS))}')


# ---- typed values ----
def typed_point(tool_name, points, values, cursor):
    """The next point [m] of a shape tool from typed `values` (metres, degrees; a missing key follows `cursor`, the
    pointer [m]): point 1 is typed as x, y; later ones by the stage's rule. ValueError for a bad stage or value."""
    tool = SHAPE_TOOLS.get(tool_name)
    if tool is None:
        raise ValueError(f'unknown shape tool {tool_name!r}; valid: {", ".join(SHAPE_TOOLS)}')
    for key, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f'{key} must be a finite number, got {value!r}')
    cursor = (float(cursor[0]), float(cursor[1])) if cursor is not None else None
    points = [(float(x), float(y)) for x, y in points]
    if not points:
        x = values.get('x', cursor[0] if cursor else None)
        y = values.get('y', cursor[1] if cursor else None)
        if x is None or y is None:
            raise ValueError('type both x and y of the first point')
        return float(x), float(y)
    stage = min(len(points), len(tool.stages)) - 1
    if stage < 0:
        raise ValueError(f'{tool.label} takes no more points')
    rule, keys = tool.stages[stage]
    unknown = sorted(set(values) - set(keys))
    if unknown:
        raise ValueError(f'{tool.label}: {unknown} cannot be typed here; valid: {", ".join(keys)}')
    first, previous = points[0], points[-1]
    pointer = cursor if cursor is not None else previous

    def signed(key, pointer_delta):
        value = values.get(key)
        if value is None:
            return pointer_delta
        return -float(value) if value > 0 and pointer_delta < 0 else float(value)   # the pointer's side

    if rule in (DELTA, HALF_DELTA):
        origin = previous if rule == DELTA else first
        factor = 1.0 if rule == DELTA else 0.5
        return (origin[0] + factor * signed('width', (pointer[0] - origin[0]) / factor),
                origin[1] + factor * signed('height', (pointer[1] - origin[1]) / factor))
    if rule == SEMI_AXES:
        return (first[0] + signed('semi_a', pointer[0] - first[0]), first[1] + signed('semi_b', pointer[1] - first[1]))
    if rule in (POLAR, POLAR_FIRST):
        origin = previous if rule == POLAR else first
        length_key = keys[0]
        pointer_length = _distance(origin, pointer)
        angle = math.radians(values['angle']) if 'angle' in values else math.atan2(pointer[1] - origin[1],
                                                                                    pointer[0] - origin[0])
        length = float(values[length_key]) if length_key in values else pointer_length
        return origin[0] + length * math.cos(angle), origin[1] + length * math.sin(angle)
    if rule == ARC_END:
        radius = _distance(first, points[1])
        angle = math.radians(values['end_angle']) if 'end_angle' in values else math.atan2(pointer[1] - first[1],
                                                                                            pointer[0] - first[0])
        return first[0] + radius * math.cos(angle), first[1] + radius * math.sin(angle)
    if rule == NORMAL:   # left of first -> second, from the second point (rectangle) / the first (ellipse axis)
        base = previous if tool.name == 'rotated_rectangle' else first
        length = _distance(first, points[1])
        if length == 0.0:
            raise ValueError('the first edge has zero length')
        normal = (-(points[1][1] - first[1]) / length, (points[1][0] - first[0]) / length)
        key = keys[0]
        pointer_offset = (pointer[0] - base[0]) * normal[0] + (pointer[1] - base[1]) * normal[1]
        offset = signed(key, pointer_offset) if tool.name == 'ellipse_axes' else (
            float(values[key]) if key in values else pointer_offset)
        return base[0] + offset * normal[0], base[1] + offset * normal[1]
    raise AssertionError(f'unhandled stage rule {rule!r}')


# ---- adding ----
def add_drawing(document, model, tool_name, objects) -> tuple:
    """Add a Drawing's objects in the shown layer (canvas_edit.layer_params for 2D kinds) as one undoable edit;
    returns (their names, note ''). Select domain adds nothing: it reframes the region (canvas_transform.select_domain)
    and returns ([], its note). Raises ValueError with the canvas message ('<tool label>: ...')."""
    tool = SHAPE_TOOLS[tool_name]
    if tool.name == DOMAIN_TOOL:
        (_, box), = objects
        return [], select_domain(document, model, box['x0'], box['y0'], box['x1'], box['y1'])
    placed = [(kind, params if kind not in PRISM_KINDS + ('point', 'line') else layer_params(model, kind, params))
              for kind, params in objects]
    try:
        return document.add_geometry_objects(placed, label=f'Draw {tool.label.lower()}'), ''
    except EDIT_ERRORS as exc:
        raise ValueError(f'{tool.label}: {error_message(exc)}') from None
