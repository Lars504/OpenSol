"""The 'shape_region' feature shared by the EM physics that have it (em_fdfd_ez / em_fdfd_hz, em_fdtd_3d; em_eme_3d with
the outline in the zx plane): its params, the core.shape_map.ShapeOutline they describe (tables whose entries are
expressions of model parameters, with exact derivatives), and its checks. The physics add apply, estimates and their
own placement rules."""
import math
from dataclasses import asdict, replace

import numpy as np

from .expression_derivatives import differentiate
from .expressions import (ExpressionError, evaluate_parameters, evaluate_scalar, expression_from_tree,
                          parse_expression, referenced_names)
from .schema import OPTIMIZATION_STUDY, Issue, Param, feature_path
from .varied_values import stays_equal

SHAPE_REGION = 'shape_region'
_WIDTHS, _POLYGON = 'widths', 'polygon'
_IN_WIDTHS, _IN_POLYGON = (('outline', (_WIDTHS,)),), (('outline', (_POLYGON,)),)

SHAPE_PARAMS = (
    Param('eps_min', 'float', 2.085, label='Permittivity outside the shape', unit='1', min=1.0,
          help='eps of the design cells outside the outline, e.g. silica 2.085 at 1.55 um.',
          tip='Permittivity of the design area around the shape, usually the cladding: 2.085 for glass at 1550 nm.'),
    Param('eps_max', 'float', 12.08, label='Permittivity inside the shape', unit='1', min=1.0,
          help="eps inside the outline, e.g. silicon 12.08 at 1.55 um. sigma_e, poles and mu_r stay the material's, "
               'not optimised: paint a lossless, non-dispersive material.',
          tip='Permittivity of the shape itself, usually the core material: 12.08 for silicon at 1550 nm.'),
    Param('variables', 'table', None, label='Shape parameters',
          columns=(('parameter', ''), ('lower bound', ''), ('upper bound', '')),
          help='What the optimization study may change: rows [parameter, lower, upper], parameter = the name of a '
               'model parameter whose own value is a number (not an expression of other parameters), lower < upper its '
               'bounds. The start is the value of the parameter, so a parameter sweep starts from several shapes. Only '
               'this outline follows the change: other uses of the parameter (geometry, mesh, sources) keep the start '
               'value (a validation warning). Every shape within the bounds should be free of self-crossings: a '
               'crossing the optimiser reaches stops the run with an error.',
          tip='The numbers the optimisation may change, one per line: the name of one of your model parameters, its '
              'smallest and its largest allowed value. The shape starts from the present value of each parameter.\n\n'
              'Example:\nw1, 0.3*um, 1.2*um'),
    Param('outline', 'choice', _WIDTHS, label='Shape given by', choices=(_WIDTHS, _POLYGON),
          choice_labels=((_WIDTHS, 'Widths along a straight axis (tapers, splitters)'),
                         (_POLYGON, 'Corner points of a polygon')),
          help="widths: a body symmetric about a straight line, its half width given at positions along the line "
               '(half_widths) and straight in between; polygon: any closed outline by its corners. Curves: more rows '
               '(no curve is fitted through them).',
          tip='Widths suit tapers and splitters that are the same on both sides of a middle line. Corner points '
              'describe any other shape.'),
    Param('axis', 'choice', 'x', label='Axis direction', choices=('x', 'y'), visible_if=_IN_WIDTHS,
          help='Direction of the middle line.', tip='The direction in which the taper or splitter runs.'),
    Param('centre', 'float', 0.0, label='Middle line at', unit='m', visible_if=_IN_WIDTHS,
          help='Coordinate of the middle line across the axis (y for axis x, x for axis y); may use the shape '
               'parameters.',
          tip='Position of the line about which the shape is mirrored: its height for a shape along x.'),
    Param('half_widths', 'table', None, label='Half widths', columns=(('position', 'm'), ('half width', 'm')),
          visible_if=_IN_WIDTHS,
          help='Rows [position, half_width] along the axis, >= 2, positions increasing, half widths > 0; both may be '
               'expressions of the model parameters, the shape parameters among them.',
          tip='The shape, one line per place along the axis: the position and half of the width there. The edges run '
              'straight from place to place. Write the name of a shape parameter where the optimisation may choose.'
              '\n\nExample:\n2*um, 0.2*um\n3*um, w1\n4*um, 0.6*um'),
    Param('extend_ends', 'bool', True, label='Continue the ends', visible_if=_IN_WIDTHS,
          help='Continue the first and last width straight on across the rest of the region, so that the shape joins '
               'the waveguides at the edges of the region whatever the first and last positions are. False: the body '
               'ends at the first and last position.',
          tip='Lets the shape run on with its first and last width up to the edge of the design area, so that it '
              'joins the waveguides there.'),
    Param('corners', 'table', None, label='Corner points', columns=(('x', 'm'), ('y', 'm')), visible_if=_IN_POLYGON,
          help='Corners [x, y] of the closed outline in order (either direction; the last joins the first), >= 3, as '
               'expressions of the model parameters. The region cuts off what lies beyond it: where the shape meets a '
               'waveguide at the edge of the region, draw it past that edge.',
          tip='The corners of the shape in order, one per line, each an x and a y position. The last corner is joined '
              'to the first. Write names of shape parameters where the optimisation may choose.\n\nExample:\n2*um, '
              '1*um\n4*um, 1*um\n4*um, y_top'),
)


def shape_params(plane) -> tuple:
    """SHAPE_PARAMS for an outline in the plane of two axis letters: plane[0] = the first corner column and the default
    axis ('zx': corners [z, x], bodies along z)."""
    first, second = plane
    changed = {
        'axis': dict(default=first, choices=(first, second)),
        'centre': dict(help=f'Coordinate of the middle line across the axis ({second} for axis {first}, {first} for '
                            f'axis {second}); may use the shape parameters.',
                       tip='Position of the line about which the shape is mirrored: its '
                           f'{second} for a shape along {first}.'),
        'corners': dict(columns=((first, 'm'), (second, 'm')),
                        help=f'Corners [{first}, {second}] of the closed outline in order (either direction; the last '
                             'joins the first), >= 3, as expressions of the model parameters. The region cuts off what '
                             'lies beyond it: where the shape meets a waveguide at the edge of the region, draw it '
                             'past that edge.',
                        tip=f'The corners of the shape in order, one per line, each a {first} and a {second} position. '
                            'The last corner is joined to the first. Write names of shape parameters where the '
                            'optimisation may choose.\n\nExample:\n2*um, 1*um\n4*um, 1*um\n4*um, x_top')}
    return tuple(replace(param, **changed.get(param.name, {})) for param in SHAPE_PARAMS)


SHAPE_DESCRIPTION = (
    'Shape design region: the selected domains are filled with eps_max inside a polygon outline and eps_min outside it '
    '(overwriting the material permittivity), and the optimization study moves the outline through a few model '
    'parameters within bounds (variables) to maximise the adjoint_objective sum J, where a design_region changes every '
    'cell. The outline is a body of given half widths along a straight axis or any polygon, its numbers expressions of '
    'the parameters; its number of corners, and so its topology, is fixed, and what lies outside the region is cut '
    'off. A cell the outline crosses gets eps = eps_min + s (eps_max - eps_min), s = the exact share of its area '
    'inside the polygon, so J changes smoothly with the parameters and its gradient (adjoint, chained in closed '
    'form through the shares, corners and expressions) is exact for the discrete model; the one exception is an edge '
    'parallel to an axis exactly on a grid line, where J has a kink and the mean slope is used (and, as for '
    'a design_region, source, port and objective lines through the region). The area mean is second-order accurate in '
    'the cell size where the electric field runs along the boundary (em_fdfd_ez), first-order where it crosses it '
    '(em_fdfd_hz, 3D): check the finished shape on a finer mesh. No filter, projection or continuation applies; the '
    'smallest width and gap follow from the bounds (the study refuses minimum_width / minimum_gap with it); a robust '
    'study moves every edge out and in by its robust_edge_shift. Other studies solve the start shape. Output field '
    "design_density = s (0 outside the region). Result 'xy' versus iteration (0 = start): series objective and per "
    "parameter '<name> position' (0 = lower, 1 = upper bound); extras variables (names), variable_start, "
    'variable_final, variable_lower, variable_upper, variable_history (one row per iteration) in the units of the '
    'parameters, vertices (corners [m] of the final outline, columns as in corners), edge_sensitivity (dJ per metre of '
    'outward shift of all edges at the last evaluated shape), fill_fraction, n_cells, n_variables, eps_min, eps_max, '
    'layout and note (the parameters that end on a bound); with several starts of the study also starts_initial, '
    'starts_final (one row per start, in the units of the parameters), starts_objective_initial and starts_objective '
    '(NaN: a start that failed). '
    'export_layout(design=...) writes the final polygon itself, cut to the region.')
SHAPE_SUMMARY = ('Marks an area holding a shape, such as a taper or a splitter, whose widths or corner points an '
                 "optimization study may adjust to improve the 'Optimization objective' features.")


class _ParameterFormulas:
    """Values of raw numbers / expressions of the model parameters and their exact derivatives by the varied ones
    (parameters that depend on a varied one included)."""

    def __init__(self, parameters, varied, raw_values):
        self._varied, self._raw_values = tuple(varied), tuple(raw_values)
        expressions = {item.name: item.expression for item in parameters}
        needed, pending = set(self._varied), [name for raw in self._raw_values for name in referenced_names(raw)]
        while pending:   # the others (of references, say) may have no value at the varied ones
            name = pending.pop()
            if name in expressions and name not in needed:
                needed.add(name)
                pending.extend(referenced_names(expressions[name]))
        expressions = {name: raw for name, raw in expressions.items() if name in needed}
        self._parameters = list(expressions.items())
        self._partials = {}      # raw expression -> {live name: Expression of its derivative}
        self._dependents = []    # live parameters other than the varied ones, each after those it uses
        self._live = set(self._varied)
        waiting = [name for name in expressions if name not in self._live]
        reached = {name: referenced_names(expressions[name]) & expressions.keys() for name in waiting}
        settled = set(self._live)
        while waiting:   # the parameters evaluated once already, so there is no cycle
            ready = [name for name in waiting if reached[name] <= settled]
            if not ready:
                raise ExpressionError(f"model parameters {', '.join(waiting)} depend on each other in a circle")
            for name in ready:
                if reached[name] & self._live:
                    self._live.add(name)
                    self._dependents.append((name, expressions[name]))
            settled.update(ready)
            waiting = [name for name in waiting if name not in settled]
        for raw in [*self._raw_values, *(raw for _, raw in self._dependents)]:
            self._differentiate(raw)

    def _differentiate(self, raw):
        if not isinstance(raw, str) or raw in self._partials:
            return
        names = referenced_names(raw) & self._live
        tree = parse_expression(raw) if names else None
        self._partials[raw] = {name: expression_from_tree(differentiate(tree, name)) for name in names}

    @property
    def unused(self) -> list:
        """The varied parameters that no raw value depends on."""
        dependents = dict(self._dependents)
        reached, pending = set(), [raw for raw in self._raw_values if isinstance(raw, str)]
        while pending:
            for name in self._partials.get(pending.pop(), ()):
                if name not in reached:
                    reached.add(name)
                    if isinstance(dependents.get(name), str):
                        pending.append(dependents[name])
        return [name for name in self._varied if name not in reached]

    def _slope(self, raw, namespace, slopes):
        total = np.zeros(len(self._varied))
        for name, partial in self._partials.get(raw, {}).items():
            total += evaluate_scalar(partial, namespace) * slopes[name]   # a derivative that is not finite raises
        return total

    def evaluate(self, varied_values):
        """(values (k,), derivatives (k, m)) of the raw values at these values of the varied parameters."""
        chosen = dict(zip(self._varied, (float(value) for value in varied_values)))
        namespace = evaluate_parameters([(name, chosen.get(name, raw)) for name, raw in self._parameters])
        slopes = dict(zip(self._varied, np.eye(len(self._varied))))
        for name, raw in self._dependents:
            slopes[name] = self._slope(raw, namespace, slopes)
        return (np.array([evaluate_scalar(raw, namespace) for raw in self._raw_values]),
                np.array([self._slope(raw, namespace, slopes) for raw in self._raw_values]))


def _varied_parameters(parameters, raw_rows) -> list:
    """Names in the first column of the raw variables table: model parameters with a value of their own, each once."""
    known, names = {item.name: item.expression for item in parameters}, []
    for index, row in enumerate(raw_rows):
        name = row[0].strip() if isinstance(row[0], str) else row[0]
        if name not in known:
            raise ValueError(f"variables row {index + 1}: the first entry must be the name of a model parameter, got "
                             f"{name!r} (parameters: {', '.join(known) or 'none'})")
        used = sorted(referenced_names(known[name]) & known.keys())
        if used:
            raise ValueError(f"variables row {index + 1}: parameter '{name}' is computed from {', '.join(used)}: vary "
                             'those instead')
        if name in names:
            raise ValueError(f"variables row {index + 1}: parameter '{name}' is listed twice")
        names.append(name)
    return names


def _body_corners(rows, row_slopes, along_first, extension):
    """(corners (2 r, 2), derivatives (2 r, 2, m)) of the symmetric body: rows = the centre, then position and half
    width per place; along_first: the body runs along the first corner column; extension [m] > 0 continues both
    ends."""
    centre, positions, half_widths = rows[0], rows[1::2], rows[2::2]
    centre_slope, position_slopes, width_slopes = row_slopes[0], row_slopes[1::2], row_slopes[2::2]
    if np.any(np.diff(positions) <= 0.0):
        place = int(np.argmax(np.diff(positions) <= 0.0))
        raise ValueError(f'has positions that do not increase (rows {place + 1} and {place + 2} of the half widths: '
                         f'{positions[place]:.6g}, {positions[place + 1]:.6g} m)')
    if np.any(half_widths <= 0.0):
        place = int(np.argmin(half_widths))
        raise ValueError(f'has a half width of {half_widths[place]:.6g} m in row {place + 1} (> 0 is needed)')
    if extension > 0.0:
        ends = np.r_[0, np.arange(positions.size), positions.size - 1]
        positions, half_widths = positions[ends], half_widths[ends]
        position_slopes, width_slopes = position_slopes[ends], width_slopes[ends]
        positions[0] -= extension
        positions[-1] += extension
    sides, slopes = [], []
    for sign in (-1.0, 1.0):
        across = centre + sign * half_widths
        side = np.column_stack([positions, across])
        slope = np.stack([position_slopes, centre_slope + sign * width_slopes], axis=1)
        sides.append(side if sign < 0.0 else side[::-1])
        slopes.append(slope if sign < 0.0 else slope[::-1])
    corners, corner_slopes = np.concatenate(sides), np.concatenate(slopes)
    return (corners, corner_slopes) if along_first else (corners[:, ::-1], corner_slopes[:, ::-1])


def shape_outline(parameters, raw_params, values, reach, plane='xy'):
    """core.shape_map.ShapeOutline of a shape_region: parameters = the model's ParameterSpecs, raw_params the feature's
    values as written, values the resolved ones, reach [m] > every extent of the model (how far extend_ends continues
    the body), plane = the axis letters of the two corner columns (shape_params). ValueError for a parameter that
    cannot be varied or has no effect."""
    from ..core.shape_map import ShapeOutline
    names = _varied_parameters(parameters, raw_params['variables'])
    table = np.array(values['variables'], dtype=np.float64)
    if values['outline'] == _WIDTHS:
        rows = raw_params.get('half_widths')
        if not rows or len(rows) < 2:
            raise ValueError('the half_widths table needs at least 2 rows')
        formulas = _ParameterFormulas(parameters, names, [raw_params.get('centre', 0.0),
                                                          *(entry for row in rows for entry in row)])
        along_first, extension = values['axis'] == plane[0], float(reach) if values['extend_ends'] else 0.0

        def vertices(varied_values):
            return _body_corners(*formulas.evaluate(varied_values), along_first, extension)
    else:
        rows = raw_params.get('corners')
        if not rows or len(rows) < 3:
            raise ValueError('the outline needs at least 3 corners')
        formulas = _ParameterFormulas(parameters, names, [entry for row in rows for entry in row])

        def vertices(varied_values):
            entries, slopes = formulas.evaluate(varied_values)
            return entries.reshape(-1, 2), slopes.reshape(-1, 2, len(names))
    if formulas.unused:
        raise ValueError(f"the outline does not depend on {', '.join(formulas.unused)}: use the name in the half "
                         'widths or corners, or remove it from the shape parameters')
    return ShapeOutline(names, table[:, 0], table[:, 1], table[:, 2], vertices)


def _other_uses(spec, physics_spec, feature_spec, names) -> list:
    """What else in the model reads one of the varied parameters: texts for the warning."""
    from .sweep_reuse import live_parameter_names, value_names
    live = live_parameter_names(spec, *names)
    uses = [(f"geometry object '{item.name}'", item.params) for item in spec.geometry]
    uses += [(f"material '{item.name}'", [item.properties, item.dispersion]) for item in spec.materials]
    uses += [(f"mesh '{item.name}'", asdict(item)) for item in spec.meshes]
    uses.append(('the domain size', [spec.domain.size_x, spec.domain.size_y, spec.domain.size_z]))
    for physics in spec.physics:
        uses.append((f"the settings of '{physics.name}'", physics.settings))
        uses += [(f"{feature.type} '{feature.name}'", feature.params) for feature in physics.features
                 if feature.enabled and not (physics.name == physics_spec.name and feature.name == feature_spec.name)]
    return [text for text, value in uses if not value_names(value).isdisjoint(live)]


def validate_shape(vctx, physics_spec, feature_spec, values, plane='xy') -> list:
    """The checks every physics shares: the outline (plane as shape_outline) at the start and at the bounds, other uses
    of its parameters, equal permittivities, a study that does not optimise."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    try:
        shape_outline(vctx.spec.parameters, feature_spec.params, values, model_reach(vctx.domain_size),
                      plane).check_bounds()
    except (ValueError, ArithmeticError) as exc:
        issues.append(Issue('error', path, str(exc)))
    else:
        names = _varied_parameters(vctx.spec.parameters, feature_spec.params['variables'])
        elsewhere = _other_uses(vctx.spec, physics_spec, feature_spec, names)
        if elsewhere and vctx.study_type == OPTIMIZATION_STUDY:
            shown = ', '.join(elsewhere[:5]) + (', ...' if len(elsewhere) > 5 else '')
            issues.append(Issue('warning', path, f"the shape parameters ({', '.join(names)}) are also used by {shown}: "
                                                 'these keep the start values while the optimisation changes the '
                                                 'shape; use parameters of their own for the shape'))
    if values['eps_min'] == values['eps_max'] and stays_equal(vctx, feature_spec.params, ('eps_min', 'eps_max')):
        issues.append(Issue('warning', path, f"eps_min equals eps_max ({values['eps_min']!r}): the shape does not "
                                             'change the permittivity, so there is nothing to optimise'))
    if vctx.study_type != OPTIMIZATION_STUDY:
        issues.append(Issue('info', path, f'shape_region keeps its start shape in a {vctx.study_type} study; only an '
                                          f'{OPTIMIZATION_STUDY} study changes it'))
    return issues


def model_reach(domain_size) -> float:
    """A length [m] beyond every extent of the model."""
    return 2.0 * math.fsum(abs(float(size)) for size in domain_size if size is not None) if domain_size else 1.0
