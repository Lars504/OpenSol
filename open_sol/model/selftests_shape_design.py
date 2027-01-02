"""Self-tests of the shape_region designs of the optimization study (cpu): area shares of a polygon on a grid and their
derivatives, the outline with its parameters and edge shifts, the adjoint gradient of a small em_fdfd_ez / em_fdfd_hz
taper and of a 3D strip (em_fdtd_3d) by the shape parameters, and a small run whose final polygon is exported."""
import math

import numpy as np

from .schema import OPTIMIZATION_STUDY, SelfTestCase
from .selftest_helpers import SubChecks, vertical_line
from .spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, ParameterSpec, PhysicsSpec,
                   SolverDefaultsSpec, StudySpec)

_SEED = 11
_AREA_TOLERANCE = 1e-10        # of a cell area; both sides are exact but for round-off
_SLOPE_STEP = 1e-5             # central differences on a grid of cells ~1 wide
_SLOPE_TOLERANCE = 1e-6        # relative; truncation ~ step^2, round-off ~ 1e-16 / step, no corner near a grid line

# 2D model: a silicon slab along x in silica with a gap of 1 um holding the shape
_PHYSICS_NAME = 'em'
_CELL = 50e-9                                  # m
_SIZE = (3.0e-6, 1.6e-6)                       # m; 60 x 32 cells and the absorbing layers
_MIDDLE, _HALF_WIDTH = 0.8e-6, 0.15e-6         # m, slab edges on grid lines
_GAP = (1.0e-6, 2.0e-6)
_POSITION_STEP = 1e-3          # step of a position between its bounds (0 .. 1), ~0.3 nm: a hundredth of a cell
# relative to the largest derivative; the adjoint is that of the discrete model. Left: single-precision permittivities
# and the third derivative (~step^2, large here because J is near its maximum: 2 % at a step of 0.01, 3e-4 at 1e-3)
_GRADIENT_TOLERANCE = 5e-3
_EDGE_STEP = 3e-11             # m; the straight ends lie on grid lines, where J has a kink: an error ~ step
_EDGE_TOLERANCE = 3e-2
_LOSS_FACTOR = 0.5             # share of the start's loss 1 - J the run may keep; the straight slab loses nothing

# 3D: the strip of em3d_fdtd_design_gradient (half model), its block holding a taper
_STEP_3D = 0.02
_TOLERANCE_3D = 0.02           # as em3d_fdtd_design_gradient: cut-off ring-down, float32 fields, difference step


# ---- polygon and outline ----
def _grid():
    """(x edges, y edges) of a graded 7 x 6 grid."""
    return (np.concatenate([[0.0], np.cumsum([1.0, 1.3, 0.8, 1.1, 0.9, 1.2, 1.0])]),
            np.concatenate([[0.0], np.cumsum([0.7, 1.1, 0.9, 1.2, 0.8, 1.0])]))


def _central(function, point, step):
    """Central differences of a scalar function by every entry of point."""
    slopes = np.zeros(point.size)
    for index in range(point.size):
        moved = [point.copy(), point.copy()]
        moved[0].flat[index] += step
        moved[1].flat[index] -= step
        slopes[index] = (function(moved[0]) - function(moved[1])) / (2.0 * step)
    return slopes.reshape(point.shape)


def _deviation(values, expected):
    return float(np.max(np.abs(values - expected)) / np.max(np.abs(expected)))


def _check_shares(_results):
    from ..core.shape_map import cell_shares, vertex_gradient
    from .polygon_booleans import boolean, box_ring
    checks, (x_edges, y_edges) = SubChecks(), _grid()
    areas = np.outer(np.diff(x_edges), np.diff(y_edges))
    ring = np.array([[-0.4, 1.1], [2.2, 0.35], [4.6, 1.7], [8.1, 0.9], [5.3, 4.9], [2.9, 3.1]])   # leaves the grid
    shares = cell_shares(ring, x_edges, y_edges)
    clipped = np.array([[boolean([[ring], [box_ring(x_edges[i], y_edges[j], x_edges[i + 1], y_edges[j + 1])]],
                                 mode='all').area() for j in range(y_edges.size - 1)] for i in range(x_edges.size - 1)])
    checks.add_error('share of every cell = clipped polygon', np.max(np.abs(shares - clipped / areas)), _AREA_TOLERANCE)
    checks.add_error('either direction', np.max(np.abs(shares - cell_shares(ring[::-1], x_edges, y_edges))),
                     _AREA_TOLERANCE)
    inside = np.array([[0.3, 0.2], [6.9, 1.3], [3.7, 5.1]])
    exact = 0.5 * abs((6.6 * 4.9) - (3.4 * 1.1))
    checks.add_relative('whole area', np.sum(areas * cell_shares(inside, x_edges, y_edges)), exact, 1e-12)

    weights = np.random.default_rng(_SEED).uniform(-1.0, 1.0, areas.shape)
    gradient = vertex_gradient(ring, x_edges, y_edges, weights)
    difference = _central(lambda moved: float(np.sum(weights * areas * cell_shares(moved, x_edges, y_edges))), ring,
                          _SLOPE_STEP)
    checks.add_error('derivative by the corners', _deviation(gradient, difference), _SLOPE_TOLERANCE)
    # a rectangle that is exactly cell (1, 1): each side has a kink there, the mean of the two one-sided slopes counts
    cell = box_ring(x_edges[1], y_edges[1], x_edges[2], y_edges[2])
    slopes = vertex_gradient(cell, x_edges, y_edges, weights)
    top = float(slopes[2:, 1].sum()) / (x_edges[2] - x_edges[1])
    checks.add_error('edge on a grid line', abs(top - 0.5 * (weights[1, 1] + weights[1, 2])), 1e-12)
    return checks.result()


def _hexagon(values):
    """A concave six-corner outline of two parameters inside _grid, with its derivatives."""
    width, height = values
    corners = np.array([[0.7, 0.4], [3.0, 1.2], [0.8 + 2.0 * width, 0.5], [6.1, 3.7 * height], [3.3, 2.9],
                        [1.2, 1.6 * width * height]])
    slopes = np.zeros((6, 2, 2))
    slopes[2, 0, 0], slopes[3, 1, 1] = 2.0, 3.7
    slopes[5, 1] = 1.6 * height, 1.6 * width
    return corners, slopes


def _check_outline(_results):
    from ..core.shape_map import ShapeMap, ShapeOutline
    from .definition_shape import _ParameterFormulas
    checks, edges = SubChecks(), _grid()
    outline = ShapeOutline(('width', 'height'), (2.2, 1.0), (1.8, 0.9), (2.6, 1.2), _hexagon)
    outline.check_bounds((-0.05, 0.0, 0.05))
    columns = np.nonzero(np.ones((edges[0].size - 1, edges[1].size - 1), dtype=bool))
    layers = np.array([0.5, 1.5, 1.0])
    cells = [np.repeat(index, layers.size) for index in columns]   # a 3D design: three cells over one another
    shape = ShapeMap(outline, *cells, *edges, 1.0, 5.0, heights=np.tile(layers, columns[0].size))
    positions = np.array([0.37, 0.52])
    codes, count = shape.value_codes()
    values = shape.permittivity(positions)
    checks.add('cells of a column share a value', count == columns[0].size
               and np.array_equal(values, np.repeat(values[::layers.size], layers.size))
               and np.array_equal(codes, np.repeat(np.arange(count), layers.size)))
    weights = np.random.default_rng(_SEED).uniform(-1.0, 1.0, values.size)
    for offset in (0.0, -0.05, 0.05):   # nominal, over- and under-etched
        shape.edge_offset = offset
        difference = _central(lambda moved: float(weights @ shape.permittivity(moved)), positions, _SLOPE_STEP)
        checks.add_error(f'derivative by the parameters, edges moved by {offset:g}',
                         _deviation(shape.density_gradient(positions, weights), difference), _SLOPE_TOLERANCE)
    shape.edge_offset = 0.0
    ring = shape.ring(positions)
    perimeter = float(np.sum(np.hypot(*(np.roll(ring, -1, axis=0) - ring).T)))
    # the covered area grows by the perimeter per unit edge shift; J = sum of value x column area / layers
    area_weights = np.outer(*(np.diff(axis) for axis in edges))[cells[0], cells[1]] / (layers.size * 4.0)
    checks.add_relative('area per edge shift = perimeter', shape.edge_gradient(positions, area_weights),
                        perimeter, 1e-10)

    parameters = [ParameterSpec('b', 'a**2 + c'), ParameterSpec('a', 2.0), ParameterSpec('c', 1.0)]
    formulas = _ParameterFormulas(parameters, ['a'], ['b*sin(a)', 'a', 3.0, 'c/b'])
    numbers, slopes = formulas.evaluate([1.3])
    b, sine, cosine = 1.3 ** 2 + 1.0, math.sin(1.3), math.cos(1.3)
    checks.add_error('expressions', np.max(np.abs(numbers - [b * sine, 1.3, 3.0, 1.0 / b])), 1e-14)
    checks.add_error('their derivatives', np.max(np.abs(slopes[:, 0] - [2.6 * sine + b * cosine, 1.0, 0.0,
                                                                        -2.6 / b ** 2])), 1e-14)

    bow_tie = np.array([[1.0, 1.0], [3.0, 3.0], [3.0, 1.0], [1.0, 3.0]])
    crossed = ShapeOutline(('width',), (1.0,), (0.5,), (2.0,),
                           lambda values: (values[0] * bow_tie, bow_tie[:, :, None]))
    checks.add_raises('a crossed outline', crossed.check_bounds)
    thin = ShapeOutline(('width',), (0.1,), (0.05,), (1.0,), lambda values: (
        np.array([[1.0, 1.0], [3.0, 1.0], [3.0, 1.0 + values[0]], [1.0, 1.0 + values[0]]]),
        np.array([[[0.0], [0.0]], [[0.0], [0.0]], [[0.0], [1.0]], [[0.0], [1.0]]])))
    checks.add_raises('an over-etch wider than the shape', lambda: thin.check_bounds((-0.06,)))
    return checks.result()


# ---- 2D models ----
_TAPER = {'outline': 'widths', 'axis': 'x', 'centre': _MIDDLE, 'eps_min': 2.085, 'eps_max': 12.08}


def _taper_spec(physics_type, shape, w1=0.22e-6, **settings):
    """The slab with its gap filled by a shape_region; parameters w1, x1 (varied) and w2, which follows w1."""
    (size_x, size_y), (gap_lo, gap_hi) = _SIZE, _GAP
    y_lo, y_hi = _MIDDLE - _HALF_WIDTH, _MIDDLE + _HALF_WIDTH
    return ModelSpec(
        title='Self-test: shape optimisation of a waveguide section',
        parameters=[ParameterSpec('w1', w1), ParameterSpec('x1', 1.42e-6), ParameterSpec('w2', '0.5*w1 + 0.075*um')],
        domain=DomainSpec(size_x=size_x, size_y=size_y),
        geometry=[GeometrySpec('input_slab', 'rectangle', {'x0': 0.0, 'y0': y_lo, 'x1': gap_lo, 'y1': y_hi}),
                  GeometrySpec('output_slab', 'rectangle', {'x0': gap_hi, 'y0': y_lo, 'x1': size_x, 'y1': y_hi}),
                  GeometrySpec('gap', 'rectangle', {'x0': gap_lo, 'y0': 0.3e-6, 'x1': gap_hi, 'y1': 1.3e-6}),
                  vertical_line('source_line', 0.6e-6, 0.0, size_y), vertical_line('output_line', 2.4e-6, 0.0, size_y)],
        materials=[MaterialSpec('silica', properties={'eps_r': 2.085}, selection=['all']),
                   MaterialSpec('silicon', properties={'eps_r': 12.08}, selection=['input_slab', 'output_slab'])],
        physics=[PhysicsSpec(_PHYSICS_NAME, physics_type, settings={'wavelength': 1.55e-6, 'pml_cells': 10}, features=[
            FeatureSpec('source', 'mode_source', ['source_line'],
                        {'mode_number': 1, 'direction': 'positive', 'power': 1.0, 'phase': 0.0}),
            FeatureSpec('through', 'adjoint_objective', ['output_line'],
                        {'quantity': 'mode_power_positive', 'mode_number': 1, 'weight': 1.0}),
            FeatureSpec('taper', 'shape_region', ['gap'], {
                **_TAPER, 'variables': [['w1', 0.05e-6, 0.35e-6], ['x1', 1.25e-6, 1.65e-6]], **shape})])],
        mesh=MeshSpec(mode='uniform', dx=_CELL),
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=OPTIMIZATION_STUDY, settings={'live_update_hz': 0.0, **settings}))


def _open_taper_spec(physics_type):
    """Ends continued by the feature, the dependent parameter w2 in a row of its own."""
    return _taper_spec(physics_type, {'extend_ends': True, 'half_widths': [
        [1.1e-6, _HALF_WIDTH], ['x1', 'w1'], [1.8e-6, 'w2'], [1.92e-6, _HALF_WIDTH]]})


def _check_taper_gradient(_results):
    from .builder import build
    checks, details = SubChecks(), {}
    for physics_type in ('em_fdfd_ez', 'em_fdfd_hz'):
        session = build(_open_taper_spec(physics_type), log=lambda level, message: None)
        try:
            session.runner.prepare()
            solver = session.runner.physics[_PHYSICS_NAME]
            region = solver.design_regions[0]

            def solve(positions, edge_offset=0.0):
                region.map.edge_offset = edge_offset
                region.set_density(positions)
                solver.materials_changed(region.array_names)
                solver.solve_harmonic(solver.omega)
                return solver.eps_sensitivity()

            start = region.density.copy()
            sensitivity = solve(start)
            eps_gradient = sum(region.gather(sensitivity.cell_gradients[name]) for name in region.array_names
                               if name in sensitivity.cell_gradients)
            gradient = region.density_gradient(eps_gradient)
            edge_gradient = region.map.edge_gradient(start, eps_gradient)
            difference = _central(lambda positions: solve(positions).objective, start, _POSITION_STEP)
            edge_difference = (solve(start, _EDGE_STEP).objective - solve(start, -_EDGE_STEP).objective) / (
                2.0 * _EDGE_STEP)
        finally:
            session.close()
        checks.add_error(f'{physics_type}: dJ/d parameters', _deviation(gradient, difference), _GRADIENT_TOLERANCE)
        checks.add_relative(f'{physics_type}: dJ/d edge shift', edge_gradient, edge_difference, _EDGE_TOLERANCE)
        details[physics_type] = {'objective': sensitivity.objective, 'gradient': gradient.tolist(),
                                 'difference': difference.tolist()}
    return checks.result(**details)


def _run_specs():
    """'nominal': the ends drawn exactly on the edges of the gap; 'robust': one iteration over shifted edges from
    each of two starts."""
    shape = {'extend_ends': False, 'half_widths': [[_GAP[0], _HALF_WIDTH], ['x1', 'w1'], [_GAP[1], _HALF_WIDTH]]}
    return {'nominal': _taper_spec('em_fdfd_ez', shape, w1=0.07e-6, max_iterations=8, tolerance=1e-4),
            'robust': _taper_spec('em_fdfd_ez', shape, w1=0.07e-6, max_iterations=1, robust='mean',
                                  robust_edge_shift=1e-8, starts=2)}


def _corner_distance(first, second):
    """Largest distance from a corner of either set to the nearest corner of the other."""
    distances = np.sqrt(np.sum((first[:, None, :] - second[None, :, :]) ** 2, axis=2))
    return float(max(distances.min(axis=0).max(), distances.min(axis=1).max()))


def _check_run(results_by_name):
    import tempfile
    from pathlib import Path

    from ..io.fab_export import write_layout
    from ..io.fab_import import read_layout
    from .expressions import evaluate_parameters
    from .fab_layout import plane_layout
    from .validate import validate
    checks, results = SubChecks(), results_by_name['nominal']
    spec = _run_specs()['nominal']
    taper, summary = results.result(_PHYSICS_NAME, 'taper'), results.summary()['optimization']
    history = np.asarray(taper['series']['objective'], dtype=np.float64)
    checks.add_bound('loss kept of the start', (1.0 - history[-1]) / (1.0 - history[0]), _LOSS_FACTOR,
                     history=history.tolist())
    final = np.asarray(taper['variable_final'], dtype=np.float64)
    visited = np.asarray(taper['variable_history'], dtype=np.float64)
    checks.add_error('history ends on the final values', np.max(np.abs(visited[-1] - final)), 0.0)
    checks.add('two variables, one row per iterate',
               summary['design_cells'] == 2 and visited.shape == (history.size, 2), visited.tolist())
    lower, upper = (np.asarray(taper[f'variable_{side}'], dtype=np.float64) for side in ('lower', 'upper'))
    margin = 1e-6 * (upper - lower)
    on_bound = {name: 'lower' if value <= low + gap else 'upper'
                for name, value, low, high, gap in zip(taper['variables'], final, lower, upper, margin)
                if value <= low + gap or value >= high - gap}
    checks.add('parameters on a bound are named', summary['at_bounds'] == on_bound
               and all(f'{name} at its {side} bound' in taper['note'] for name, side in on_bound.items())
               and bool(taper['note']) == bool(on_bound), (on_bound, summary['at_bounds'], taper['note']))
    w1, x1 = final
    across = np.array([-_HALF_WIDTH, -w1, -_HALF_WIDTH])
    wanted = np.concatenate([np.column_stack([[_GAP[0], x1, _GAP[1]], _MIDDLE + sign * across])
                             for sign in (1.0, -1.0)])
    vertices = np.asarray(taper['vertices'], dtype=np.float64)
    checks.add_error('corners of the final parameters [m]', _corner_distance(vertices, wanted), 1e-15)
    parameters = evaluate_parameters(spec.parameters)
    layout = plane_layout(spec, parameters, designs=[(_PHYSICS_NAME, 'taper', taper['layout'])])
    exported = {layer.name: layer.loops for layer in layout.layers}.get(f'{_PHYSICS_NAME}.taper', ())
    checks.add('one exported polygon', len(exported) == 1, len(exported))
    if len(exported) == 1:
        checks.add_error('exported corners = final corners [m]', _corner_distance(exported[0], vertices), 1e-15)
    with tempfile.TemporaryDirectory(prefix='open_sol_shape_') as folder:
        path = Path(folder) / 'taper.gds'
        write_layout(layout, path, database_unit=1e-11, layer_numbers={'silicon': 1, f'{_PHYSICS_NAME}.taper': 2})
        read, _ = read_layout(path)
    written = {layer.name: layer.loops for layer in read.layers}.get('2/0', ())
    checks.add_error('GDSII corners [m]', _corner_distance(written[0], vertices) if len(written) == 1 else math.nan,
                     1e-11)

    robust = results_by_name['robust']
    record = robust.summary()['optimization']
    scenarios = record['scenario_objectives']
    checks.add('three scenarios', sorted(scenarios) == ['dilated', 'eroded', 'nominal']
               and len(set(scenarios.values())) == 3, scenarios)
    starts = record['starts']
    best = starts[record['best_start'] - 1]
    checks.add('the best of two starts is kept', len(starts) == 2
               and best['objective'] == max(start['objective'] for start in starts), starts)
    checks.add_relative('J of the best start', record['objective_final'], best['objective'], 1e-7)
    checks.add_relative('robust J is their mean', record['objective_final'], np.mean(list(scenarios.values())), 1e-12)
    checks.add('edge sensitivity', math.isfinite(record['edge_sensitivities'][0]), record['edge_sensitivities'])

    def errors(change):
        changed = _run_specs()['nominal']
        change(changed, changed.physics[0].features[-1].params)
        return ' | '.join(issue.message for issue in validate(changed) if issue.level == 'error')

    checks.add('the model is valid', not errors(lambda changed, params: None))
    for name, change, words in (
            ('minimum width refused', lambda changed, params: changed.study.settings.update(minimum_width=1e-7),
             'do not apply to a shape_region'),
            ('unknown parameter', lambda changed, params: params.update(variables=[[3.0, 1.0, 4.0]]),
             'name of a model parameter'),
            ('dependent parameter', lambda changed, params: params.update(variables=[['w2', 0.05e-6, 0.3e-6]]),
             'is computed from w1'),
            ('unused parameter', lambda changed, params: params.update(half_widths=[[1e-6, 'w1'], [2e-6, 'w1']]),
             'does not depend on x1'),
            ('positions that cross', lambda changed, params: params.update(
                variables=[['w1', 0.05e-6, 0.35e-6], ['x1', 1.25e-6, 2.5e-6]]), 'positions that do not increase')):
        message = errors(change)
        checks.add(name, words in message, message)
    return checks.result(history=history.tolist(), final=final.tolist())


# ---- 3D ----
def _check_strip_gradient(_results):
    from ..physics.em3d.selftests_fdtd_design3d import guide_design_spec
    from .builder import build
    spec = guide_design_spec(True, 'z', {'through': {'port': 'output', 'direction': 'positive'}})
    block = spec.geometry[1].params
    middle = 0.5 * (block['x0'] + block['x1'])
    spec.parameters = [ParameterSpec('w1', 0.11e-6), ParameterSpec('x1', middle + 0.01e-6)]
    for feature in spec.physics[0].features:
        if feature.name == 'design':
            feature.type = 'shape_region'
            feature.params = {'eps_min': 1.0, 'eps_max': 12.0, 'half_widths': [
                [block['x0'], 0.15e-6], ['x1', 'w1'], [block['x1'], 0.15e-6]],
                'variables': [['w1', 0.06e-6, 0.19e-6], ['x1', middle - 0.1e-6, middle + 0.1e-6]]}
    checks = SubChecks()
    session = build(spec, log=lambda level, message: None)
    try:
        solver = session.sim.physics[_PHYSICS_NAME]
        settings = spec.study.settings
        solver.configure_design_pulses(settings['auto_shutoff'], settings['max_duration'])
        region = solver.design_regions[0]

        def solve(positions):
            region.set_density(positions)
            solver.materials_changed(region.array_names)
            return solver.solve_design()

        start = region.density.copy()
        sensitivity = solve(start)
        gradient = region.density_gradient(sum(region.gather(values)
                                               for values in sensitivity.cell_gradients.values()))
        direction = np.where(gradient >= 0.0, 1.0, -0.6)   # no cancellation between the two parameters
        difference = (solve(start + _STEP_3D * direction).objective - solve(start - _STEP_3D * direction).objective) / (
            2.0 * _STEP_3D)
        checks.add_relative('dJ along the gradient signs', float(gradient @ direction), difference, _TOLERANCE_3D,
                            gradient=gradient.tolist())
        shares = np.zeros(region.host_mask.shape)
        shares[region.host_mask] = region.physical_density()
        checks.add('one mask over the height', bool(np.all(shares == shares[:, :, :1]))
                   and bool(np.any((shares > 0.0) & (shares < 1.0))))
    finally:
        session.close()
    return checks.result(objective=sensitivity.objective)


SHAPE_DESIGN_SELFTEST_CASES = (
    SelfTestCase(
        'shape_cell_shares', 'Area shares of a polygon on a grid and their derivatives',
        'CPU, no run (core.shape_map). A concave polygon with slanted edges that leaves a graded 7 x 6 grid: the share '
        'of every cell against the polygon clipped to the cell (model.polygon_booleans) and a triangle against its '
        f'area, within {_AREA_TOLERANCE:g}; the closed-form derivative of a random weighting by all corner coordinates '
        f'against central differences (step {_SLOPE_STEP:g}, relative {_SLOPE_TOLERANCE:g}); an edge exactly on a grid '
        'line gets the mean of its two one-sided slopes.',
        specs=dict, check=_check_shares, backends=('cpu',)),
    SelfTestCase(
        'shape_outline_chain', 'Shape parameters, edge shifts and expressions to cell values',
        'CPU, no run. An outline of two parameters on a z-extruded cell set: d(weighted values)/d parameters against '
        'central differences, as drawn and with every edge moved in and out (mitred corners); the covered area grows '
        'by the perimeter per unit edge shift; derivatives of expressions through a dependent model parameter against '
        'the closed form; a crossed outline and an over-etch wider than the shape are refused.',
        specs=dict, check=_check_outline, backends=('cpu',)),
    SelfTestCase(
        'em_fdfd_shape_gradient', 'Adjoint gradient of a taper by its shape parameters',
        'em_fdfd_ez and em_fdfd_hz, 80 x 52 cells of 50 nm, 7 direct solves each: dJ/d parameters (transmitted mode '
        'power; a width, a position, and a second width that follows the first) and dJ/d edge shift against central '
        f'differences of J, relative {_GRADIENT_TOLERANCE:g} and {_EDGE_TOLERANCE:g} (what is left of '
        'the differences at these steps).',
        specs=dict, check=_check_taper_gradient, backends=('cpu',)),
    SelfTestCase(
        'em_fdfd_shape_optimization', 'Shape optimisation of a waveguide neck and its exported polygon',
        'em_fdfd_ez, 80 x 52 cells. A neck in a slab waveguide (launched power 1 W/m) is opened by up to 8 iterations '
        'over its half width and position; the straight slab, which loses nothing, lies within the bounds, so at most '
        f'{_LOSS_FACTOR:g} of the initial loss may stay (uncalibrated). The final corners follow from the final '
        'parameters, and the exported layer and its GDSII file hold the same corners. One robust iteration over edges '
        'moved by 10 nm gives three scenarios, from two starts of which the better is kept. The note names the '
        'parameters that end on a bound. Bad settings are validation errors.',
        specs=_run_specs, check=_check_run),
    SelfTestCase(
        'em3d_fdtd_shape_gradient', 'em_fdtd_3d gradient of a strip section by its shape parameters',
        'The half model of em3d_fdtd_design_gradient with a two-parameter taper mirrored about y = 0 in place of the '
        'densities: the adjoint derivative of the transmitted mode power along one direction against a central '
        f'difference, relative {_TOLERANCE_3D:g} (as that test: estimated, not calibrated). 6 pulses on 24 000 cells.',
        specs=dict, check=_check_strip_gradient, backends=('cpu',)),
)
