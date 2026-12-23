"""Design-rule check of a layout (CPU, host numpy): minimum width, gap, separation of two layers, enclosure of one layer
by another, area and corner angle of the layers of a model.fab_layout Layout, on the exact outlines
(model.polygon_spacing), never on pixels. A first check of a drawing before it leaves the desk: it does not replace the
check with the foundry's own rule deck.

A rule is a LayoutRule or its dict, e.g. {'rule': 'width', 'layer': '1/0', 'minimum': 2e-7}: see RULES for what each
kind measures. Shapes of one layer that overlap or share an edge are one shape (the readers of io.fab_import unite
them), so they have no gap between them; what is measured is the drawn outline, without process bias."""
import math
from dataclasses import dataclass

import numpy as np

from .polygon_booleans import _inside, ring_area
from .polygon_spacing import corner_spots, facing_spots, region_spots

# rule: (takes a second layer, unit of minimum, what is measured)
RULES = {
    'width': (False, 'm', 'the layer is nowhere narrower than minimum: distance through the shape between two walls '
                          'that face each other (up to 47 deg from parallel), a corner taken as the point it is. A '
                          'corner of a shape sharper than 47 deg has width 0 at its tip; square and rounded corners '
                          'and bends are no violation'),
    'gap': (False, 'm', 'no two outlines of the layer come closer than minimum, and no slot, notch or hole is '
                        'narrower: the same measure through the space around the shapes. Shapes that meet in a point '
                        'have gap 0'),
    'separation': (True, 'm', 'every point of layer is at least minimum away from every point of other (straight '
                              'distance); 0 where they touch or overlap'),
    'enclosure': (True, 'm', 'every point of layer lies inside other, at least minimum from its outline (straight '
                             'distance); 0 where other does not cover it'),
    'area': (False, 'm^2', 'every shape of the layer, its holes taken off, has at least this area'),
    'angle': (False, 'deg', 'no corner is sharper than minimum, through the shape or, at an inward corner, through the '
                            'space beside it'),
}
RULE_KEYS = ('rule', 'layer', 'minimum', 'other')
DEFAULT_SLACK = 1e-12       # [m]: round-off of coordinates in metres, far below any database unit
_ROUND_OFF = 1e-13          # [m] points closer than this are one ...
_RELATIVE_ROUND_OFF = 2e-12  # ... or than this part of the largest coordinate (the booleans snap at 1e-12 of it)
_ANGLE_SLACK = 1e-6         # [deg]
_AREA_SLACK = 1e-9          # relative


@dataclass(frozen=True)
class LayoutRule:
    """One rule: rule (a key of RULES), layer (its name in the layout: 'layer/datatype' of a GDS file), minimum [m; area
    m^2; angle deg] and, for separation and enclosure, other: the second layer. ValueError for a wrong one."""
    rule: str
    layer: str
    minimum: float
    other: str | None = None

    def __post_init__(self):
        if self.rule not in RULES:
            raise ValueError(f"unknown layout rule {self.rule!r}: use {', '.join(RULES)}")
        two_layers = RULES[self.rule][0]
        if not (isinstance(self.layer, str) and self.layer):
            raise ValueError(f'layout rule {self.rule}: layer must be the name of a layer, got {self.layer!r}')
        if two_layers and not (isinstance(self.other, str) and self.other):
            raise ValueError(f'layout rule {self.rule} of layer {self.layer!r} compares two layers: give other, the '
                             'name of the second')
        if not two_layers and self.other is not None:
            raise ValueError(f'layout rule {self.rule} is about one layer: leave out other (separation is the gap '
                             'between two layers)')
        if two_layers and self.other == self.layer:
            raise ValueError(f"layout rule {self.rule} compares two different layers, got {self.layer!r} twice (rule "
                             "'gap' checks a layer against itself)")
        number = not isinstance(self.minimum, bool) and isinstance(self.minimum, (int, float, np.number))
        if not (number and math.isfinite(self.minimum) and self.minimum > 0.0):
            raise ValueError(f'layout rule {self.text}: minimum must be a number > 0 in {self.unit}, got '
                             f'{self.minimum!r}')
        if self.rule == 'angle' and not self.minimum <= 180.0:
            raise ValueError(f'layout rule {self.text}: a corner angle is at most 180 deg, got {self.minimum!r}')

    @property
    def unit(self) -> str:
        return RULES[self.rule][1]

    @property
    def text(self) -> str:
        """'gap of 1/0', 'enclosure of 2/0 in 1/0'."""
        joint = {'separation': ' from ', 'enclosure': ' in '}.get(self.rule)
        return f'{self.rule} of {self.layer}' + (f'{joint}{self.other}' if joint and self.other else '')


def layout_rules(rules) -> list:
    """LayoutRules of a rule, or a list of rules, each a LayoutRule or a dict with the keys RULE_KEYS; ValueError for
    none and for unknown or missing keys."""
    if isinstance(rules, (LayoutRule, dict)):
        rules = [rules]
    if not isinstance(rules, (list, tuple)):
        raise ValueError(f'layout rules must be a list of rules, got {type(rules).__name__}')
    if not rules:
        raise ValueError('no layout rules given: nothing would be checked')
    result = []
    for index, entry in enumerate(rules):
        if isinstance(entry, LayoutRule):
            result.append(entry)
            continue
        if not isinstance(entry, dict):
            raise ValueError(f'layout rule {index + 1}: expected a dict with {", ".join(RULE_KEYS)}, got '
                             f'{type(entry).__name__}')
        unknown, missing = sorted(set(entry) - set(RULE_KEYS), key=str), sorted(set(RULE_KEYS[:3]) - set(entry))
        if unknown or missing:
            raise ValueError(f"layout rule {index + 1}: keys are rule, layer, minimum (SI units) and other; unknown: "
                             f"{', '.join(map(str, unknown)) or 'none'}, missing: {', '.join(missing) or 'none'}")
        result.append(LayoutRule(**entry))
    return result


def rule_of_text(text) -> LayoutRule:
    """LayoutRule of 'RULE:LAYER=MINIMUM' or 'RULE:LAYER,OTHER=MINIMUM' (SI units), e.g. 'gap:1/0=2e-7' and
    'enclosure:2/0,1/0=1e-7'; ValueError for anything else."""
    kind, colon, rest = text.partition(':')
    layers, equals, number = rest.rpartition('=')
    try:
        minimum = float(number)
    except ValueError:
        minimum = None
    kind = kind.strip()
    if not colon or not equals or minimum is None:
        raise ValueError(f'a layout rule is RULE:LAYER=MINIMUM or RULE:LAYER,OTHER=MINIMUM (SI units), got {text!r}')
    if kind in RULES and RULES[kind][0]:
        layer, _, other = layers.partition(',')
        return LayoutRule(kind, layer.strip(), minimum, other.strip())
    return LayoutRule(kind, layers.strip(), minimum)


# ---- the check ----
def check_rules(layout, rules, slack=None) -> dict:
    """Check the plane layers of a Layout (its rings as the readers of io.fab_import return them: united, outer loops
    counter-clockwise, holes clockwise) against rules (layout_rules). slack [m]: a length passes down to minimum -
    slack (default 1e-12 m, round-off only: a length equal to minimum passes; about 1.5 grid steps let slanted and
    curved outlines pass whose points were rounded to the grid).
    {'passed', 'n_violations', 'slack' [m], 'rules': [{'rule', 'layer', 'other', 'minimum', 'unit', 'passed',
    'n_violations', 'smallest' (None without one)}], 'violations': [{'index' (of the rule), 'rule', 'layer', 'other',
    'minimum', 'measured', 'unit', 'kind', 'points' ((x, y), (x, y)) [m], 'box' (x_lo, y_lo, x_hi, y_hi) [m]}] by rule,
    smallest first, 'unchecked_layers'}. One violation is one place, however many edges it spans: the point pair of its
    smallest value and the box around all of it. ValueError for a layer the layout does not have or a solid one."""
    rules = layout_rules(rules)
    layers = {layer.name: layer for layer in layout.layers}
    used = list(dict.fromkeys(name for rule in rules for name in (rule.layer, rule.other) if name is not None))
    unknown = [name for name in used if name not in layers or not (layers[name].loops
                                                                   or layers[name].triangles is not None)]
    if unknown:
        notes = f" ({'; '.join(layout.notes)})" if layout.notes else ''
        raise ValueError(f"the layout has no shapes on the layer {', '.join(map(repr, unknown))}, so its rules cannot "
                         f"be checked; layers with shapes: {', '.join(layers) or 'none'}{notes}")
    solid = [name for name in used if layers[name].triangles is not None]
    if solid:
        raise ValueError(f"layout rules are about plane layers: {', '.join(map(repr, solid))} is a solid (STL)")
    largest = max(float(np.abs(ring).max()) for name in used for ring in layers[name].loops)
    round_off = max(_ROUND_OFF, _RELATIVE_ROUND_OFF * largest)
    if slack is None:
        slack = max(DEFAULT_SLACK, 2.0 * round_off)
    elif not (math.isfinite(slack) and slack >= 0.0):
        raise ValueError(f'slack must be a length >= 0 m, got {slack!r}')
    records, violations = [], []
    for index, rule in enumerate(rules):
        places = _violations(rule, layers, slack, round_off)
        entry = {'rule': rule.rule, 'layer': rule.layer, 'other': rule.other, 'minimum': float(rule.minimum),
                 'unit': rule.unit}
        records.append({**entry, 'passed': not places, 'n_violations': len(places),
                        'smallest': places[0][0] if places else None})
        violations += [{'index': index, **entry, 'measured': measured, 'kind': kind, 'points': points, 'box': box}
                       for measured, kind, points, box in places]
    return {'passed': not violations, 'n_violations': len(violations), 'slack': float(slack), 'rules': records,
            'violations': violations, 'unchecked_layers': [name for name in layers if name not in used]}


def _violations(rule, layers, slack, round_off) -> list:
    """[(measured value, kind, points, box)] of one rule, smallest first."""
    rings = list(layers[rule.layer].loops)
    if rule.rule == 'area':
        return _small_shapes(rings, rule.minimum * (1.0 - _AREA_SLACK))
    if rule.rule == 'angle':
        return [(math.degrees(spot.distance), 'corner', spot.points, spot.box)
                for spot in corner_spots(rings, math.radians(rule.minimum - _ANGLE_SLACK), round_off)]
    reach = float(rule.minimum) - slack
    if not reach > 2.0 * round_off:
        raise ValueError(f'layout rule {rule.text}: minimum {rule.minimum:g} m is not above the slack ({slack:g} m) '
                         'and round-off of the coordinates')
    if rule.rule == 'width':
        return [(spot.distance, 'width', spot.points, spot.box) for spot in facing_spots(rings, reach, round_off)]
    if rule.rule == 'gap':
        return [(spot.distance, 'notch' if spot.rings[0] == spot.rings[1] else 'gap', spot.points, spot.box)
                for spot in facing_spots(rings, reach, round_off, inside=False)]
    enclosed = rule.rule == 'enclosure'
    zero = 'not covered' if enclosed else 'overlap'   # touching outlines included
    return [(spot.distance, zero if spot.distance <= round_off else rule.rule, spot.points, spot.box)
            for spot in region_spots(rings, list(layers[rule.other].loops), reach, round_off, inside=enclosed)]


def _small_shapes(rings, minimum) -> list:
    """[(area, 'area', points, box)] of the shapes (an outer loop without the holes directly in it) below minimum."""
    areas = np.array([ring_area(ring) for ring in rings])
    boxes = np.array([(*ring.min(axis=0), *ring.max(axis=0)) for ring in map(np.asarray, rings)])
    outer, holes = np.flatnonzero(areas > 0.0), np.flatnonzero(areas < 0.0)
    places = []
    for index in outer.tolist():
        whole, box = float(areas[index]), boxes[index]
        area = whole
        own = holes[np.all(boxes[holes, :2] >= box[:2], axis=1) & np.all(boxes[holes, 2:] <= box[2:], axis=1)]
        if area >= minimum and area + float(areas[own].sum()) < minimum:   # only then its holes matter
            for hole in own.tolist():
                probe = 0.5 * (rings[hole][0] + rings[hole][1])
                holders = [other for other in outer[areas[outer] <= whole].tolist() if _inside(rings[other], probe)]
                if holders and min(holders, key=lambda other: areas[other]) == index:
                    area += float(areas[hole])
        if area < minimum:
            corner = tuple(map(float, rings[index][0]))
            places.append((area, 'area', (corner, corner), tuple(box.tolist())))
    return sorted(places)


def violation_text(violation) -> str:
    """One line: what was measured, against what, and where (lengths in nm, positions in um)."""
    unit = violation['unit']
    scale, shown = {'m': (1e9, 'nm'), 'm^2': (1e12, 'um^2'), 'deg': (1.0, 'deg')}[unit]
    (x0, y0), (x1, y1) = violation['points']
    place = f'({x0 * 1e6:.6g}, {y0 * 1e6:.6g})'
    if (x0, y0) != (x1, y1):
        place += f' to ({x1 * 1e6:.6g}, {y1 * 1e6:.6g})'
    return (f"{violation['kind']} {violation['measured'] * scale:.6g} {shown}, minimum "
            f"{violation['minimum'] * scale:.6g} {shown}, at {place} um")
