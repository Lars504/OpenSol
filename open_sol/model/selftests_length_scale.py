"""Self-tests of the minimum width / gap of density designs (CPU): the method of moving asymptotes on an analytic
problem, the length-scale constraint and its gradient, the measured lengths and the clean-up on synthetic shapes, the
extruded density map, the outline and its GDSII round trip, and one small design run with the lengths on."""
import math

import numpy as np

from .schema import OPTIMIZATION_STUDY, SelfTestCase
from .selftest_helpers import SubChecks
from .spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                   SolverDefaultsSpec, StudySpec)

_CELL = 20e-9                  # m, cell of the synthetic designs
_STEP = 1e-6                   # density step of the central differences
_GRADIENT_TOLERANCE = 1e-5     # relative; the constraint is C1 with kinked curvature: difference error ~ step
_CHAIN_TOLERANCE = 1e-6        # relative; the extruded chain is smooth, round-off ~ 1e-16 / step
_AREA_TOLERANCE = 5e-3         # relative; chords and linear interpolation of a circle ~ (cell / radius)^2 / 6
_THRESHOLD_TOLERANCE = 1e-4    # the tabulated cone integral (trapezoidal rule, 4000 intervals)
_BEAM_TOLERANCE = 1e-4         # relative; MMA iterates after _BEAM_ITERATIONS steps
_BEAM_ITERATIONS = 40

# spreader_length_scale: a 1 x 1 mm heat plate of 40 um cells, wholly the design, cooled at a block on x_lo
_PLATE = 1.0e-3
_PLATE_CELL = 4e-5
_PLATE_LENGTH = 3.0 * _PLATE_CELL
_SINK = {'x0': 0.0, 'y0': 0.44e-3, 'x1': 0.08e-3, 'y1': 0.56e-3}


def _design_map(x_widths, y_widths, radius=0.0, beta=0.0, eta=0.5, mask=None):
    """DesignMap of a planar design from (0, 0) with these cell widths [m]."""
    from ..core.design_density import DesignMap
    widths = [np.asarray(values, dtype=np.float64) for values in (x_widths, y_widths)]
    centres = [np.cumsum(values) - 0.5 * values for values in widths]
    if mask is None:
        mask = np.ones((widths[0].size, widths[1].size), dtype=bool)
    cell_i, cell_j = np.nonzero(mask)
    return DesignMap(cell_i, cell_j, *centres, *widths, 1.0, 2.0, radius, beta, eta)


def _image_map(image, radius=0.0, beta=0.0):
    """DesignMap whose cells of size _CELL are those of the 2D image (density order = C order)."""
    return _design_map(*(np.full(count, _CELL) for count in image.shape), radius, beta)


def _stripes(runs, n_y):
    """0 / 1 image of lines along y: runs = [(cells, solid), ...] along x."""
    return np.repeat(np.concatenate([np.full(count, float(solid)) for count, solid in runs])[:, None], n_y, axis=1)


# ---- optimizer ----
def _check_beam(_results):
    """Svanberg's five-segment cantilever: minimise 0.0624 sum x under sum a_i / x_i^3 <= 1; x_i ~ a_i^(1/4) gives the
    minimum 0.0624 (sum a_i^(1/4))^(4/3). Once more with the interior-point iteration alone."""
    from ..core import mma
    loads = np.array([61.0, 37.0, 19.0, 7.0, 1.0])
    roots = loads ** 0.25
    expected = 0.0624 * float(roots.sum()) ** (4.0 / 3.0)
    designs, newton_steps = [], mma._NEWTON_STEPS
    for mma._NEWTON_STEPS in (0, newton_steps):   # the last one: the kept setting
        steps, design = mma.MovingAsymptotes(np.ones(5), np.full(5, 10.0), move=0.5), np.full(5, 5.0)
        for _ in range(_BEAM_ITERATIONS):
            design = steps.step(design, np.full(5, 0.0624), [float(np.sum(loads / design ** 3)) - 1.0],
                                -3.0 * loads / design ** 4)
        designs.append(design)
    checks = SubChecks()
    checks.add_relative('weight, interior point', 0.0624 * designs[0].sum(), expected, _BEAM_TOLERANCE)
    checks.add_relative('weight', 0.0624 * design.sum(), expected, _BEAM_TOLERANCE)
    checks.add_bound('constraint', float(np.sum(loads / design ** 3)) - 1.0, _BEAM_TOLERANCE)
    checks.add_error('segments', np.max(np.abs(design / (roots * float(roots.sum()) ** (1.0 / 3.0)) - 1.0)), 1e-2)
    checks.add_raises('x outside its bounds', lambda: steps.step(np.full(5, 11.0), np.ones(5), [0.0], np.ones(5)))
    return checks.result(design=design.tolist())


# ---- constraint ----
def _check_constraint(_results):
    from ..core.length_scale import LengthScaleConstraint, erosion_threshold
    checks = SubChecks()
    # a strip as wide as the filter radius: 2 M(1/2), M the normalised integral of sqrt(1 - t^2) - t^2 arcosh(1 / t)
    root = math.sqrt(0.75)
    first = 0.5 * (0.5 * root + math.asin(0.5))
    second = math.acosh(2.0) / 24.0 + (math.asin(0.5) - 0.5 * root) / 6.0
    checks.add_error('threshold, width = radius',
                     abs(erosion_threshold(1e-7, 1e-7) - (first - second) / (math.pi / 6.0)), _THRESHOLD_TOLERANCE)
    checks.add_raises('width of two radii', lambda: erosion_threshold(2e-7, 1e-7))

    rng = np.random.default_rng(3)
    mask = np.ones((12, 10), dtype=bool)
    mask[:3, :2] = False
    design_map = _design_map(np.linspace(15e-9, 25e-9, 12), np.full(10, _CELL), 50e-9, 4.0, 0.45, mask)
    constraint = LengthScaleConstraint(design_map.layout, 40e-9, 50e-9, 0.45)
    density = rng.uniform(0.1, 0.9, design_map.n_variables)
    values, gradients = constraint.evaluate(design_map, density)
    checks.add('both constraints active', bool(np.all(values > -0.99)), values.tolist())
    worst = 0.0
    for _ in range(4):
        direction = rng.normal(size=density.size)
        above, _ = constraint.evaluate(design_map, density + _STEP * direction)
        below, _ = constraint.evaluate(design_map, density - _STEP * direction)
        slopes = gradients @ direction
        scale = np.maximum(np.abs(slopes), 1e-2 * np.linalg.norm(gradients, axis=1) * np.linalg.norm(direction))
        worst = max(worst, float(np.max(np.abs((above - below) / (2.0 * _STEP) - slopes) / scale)))
    checks.add_error('gradient against central differences', worst, _GRADIENT_TOLERANCE)

    wide = _stripes([(4, 1), (8, 0), (8, 1), (8, 0), (4, 1)], 16)      # 160 nm lines and gaps
    thin = _stripes([(10, 0), (4, 1), (10, 0)], 16)                    # an 80 nm line
    for name, image, satisfied in (('compliant lines', wide, (True, True)), ('thin line', thin, (False, True)),
                                   ('narrow gap', 1.0 - thin, (True, False))):
        # steep: at a low beta the half-projected ridge of a too thin line counts as too narrow a gap as well
        pattern = _image_map(image, 100e-9, 32.0)
        values, _ = LengthScaleConstraint(pattern.layout, 100e-9, 100e-9).evaluate(pattern, image.ravel())
        checks.add(name, tuple(bool(value < 0.0) for value in values) == satisfied, values.tolist())
    return checks.result()


# ---- measurement and clean-up ----
def _measured(image, width, gap, threshold=0.5, **options):
    from ..core.length_scale import measure_lengths
    return measure_lengths(_image_map(image).layout, image.ravel(), threshold, width, gap, **options)


def _radial(count, centre, radius, hole=0.0):
    """Densities of a disc (or ring) of these radii [m] around centre on count x count cells: 1/2 on its edge, a ramp of
    8 cells across it."""
    positions = _CELL * (np.arange(count) + 0.5)
    distance = np.hypot(positions[:, None] - centre[0], positions[None, :] - centre[1])
    depth = radius - distance if not hole else np.minimum(radius - distance, distance - hole)
    return np.clip(0.5 + depth / (8.0 * _CELL), 0.0, 1.0)


def _check_measure(_results):
    checks = SubChecks()

    def lengths(name, record, width, gap):
        """The measured pair within one cell (inf expected: inf)."""
        for label, value, expected in (('width', record['minimum_width'], width), ('gap', record['minimum_gap'], gap)):
            passed = value == expected if math.isinf(expected) else abs(value - expected) <= _CELL
            checks.add(f'{name}: {label}', passed, value, expected=expected)

    lines = _stripes([(5, 1), (7, 0)] * 4, 20)                          # 100 nm lines, 140 nm gaps
    record = _measured(lines, 100e-9, 140e-9)
    lengths('lines', record, 100e-9, 140e-9)
    checks.add('lines pass', record['passed'] and not record['violations'], record['n_violations'])
    record = _measured(lines, 130e-9, 140e-9)
    checks.add('lines fail a wider request', not record['passed'] and record['violations'][0][0] == 'solid',
               record['violations'])
    lengths('disc', _measured(_radial(30, (300e-9, 300e-9), 100e-9), 200e-9, 0.0), 200e-9, math.inf)
    square = np.zeros((30, 30))
    square[10:20, 10:20] = 1.0
    lengths('square (corners are no violation)', _measured(square, 200e-9, 0.0), 200e-9, math.inf)
    neck = np.zeros((40, 30))
    neck[5:18, 8:22] = neck[21:34, 8:22] = 1.0
    neck[18:21, 14:16] = 1.0
    record = _measured(neck, 120e-9, 0.0)
    checks.add_error('neck', abs(record['minimum_width'] - 2.0 * _CELL), _CELL)
    checks.add('neck fails', not record['passed'], record['violations'])
    half = _stripes([(2, 0), (20, 1)], 20)
    lengths('half a gap on the rim', _measured(half, 0.0, 100e-9), math.inf, math.inf)
    lengths('half a gap on a mirror plane',
            _measured(half, 0.0, 100e-9, mirrors=((0.0, None), (None, None))), math.inf, 4.0 * _CELL)
    outside = np.ones((22, 20), dtype=bool)
    edges = _CELL * np.arange(-1, 22), _CELL * np.arange(21)
    record = _measured(half, 0.0, 100e-9, surroundings=(*edges, outside))
    lengths('gap to the fixed structure', record, math.inf, 2.0 * _CELL)
    return checks.result()


def _check_cleanup(_results):
    from ..core.length_scale import cleaned_design
    image = np.zeros((60, 60))
    image[5:25, 5:25] = image[27:47, 5:25] = 1.0      # a gap of 2 cells
    image[5:47, 34:36] = 1.0                          # a line of 2 cells
    image[5:20, 44:55] = image[25:40, 44:55] = 1.0    # joined by a neck of 2 cells
    image[20:25, 48:50] = 1.0
    length = 5.0 * _CELL
    before = _measured(image, length, length)
    layout = _image_map(image).layout
    solid = cleaned_design(layout, image.ravel(), 0.5, length, length).reshape(image.shape)
    after = _measured(solid.astype(np.float64), length, length)
    checks = SubChecks()
    checks.add('violations found', not before['passed'] and before['n_violations'] >= 3, before['violations'])
    checks.add('clean design passes', after['passed'], after['violations'],
               minimum_width=after['minimum_width'], minimum_gap=after['minimum_gap'])
    checks.add('inside of the wide parts kept', bool(solid[8:22, 8:22].all() and solid[30:44, 8:22].all()))
    checks.add('thin line removed', not solid[8:44, 34:36].any())
    checks.add('empty space kept', not solid[52:, :].any())
    return checks.result()


# ---- extruded map ----
def _check_extruded(_results):
    from ..core.design_density import DesignMap
    checks = SubChecks()
    x_widths, y_widths, heights = np.linspace(1.0, 1.5, 6), np.full(5, 1.2), 3
    x_edges, y_edges = (np.concatenate([[0.0], np.cumsum(widths)]) for widths in (x_widths, y_widths))
    x, y = (0.5 * (edges[:-1] + edges[1:]) for edges in (x_edges, y_edges))
    grid_x, grid_y, _ = np.meshgrid(x, y, np.arange(heights), indexing='ij')
    volumes = np.repeat(np.outer(x_widths, y_widths).ravel(), heights)
    settings = dict(filter_radius=2.6, projection_beta=5.0, projection_eta=0.4)
    design_map = DesignMap.extruded(np.column_stack([grid_x.ravel(), grid_y.ravel()]), volumes, x_edges, y_edges,
                                    2.0, 12.0, **settings)
    planar = _design_map(x_widths, y_widths, 2.6, 5.0, 0.4)
    checks.add('one density per column', (design_map.n_variables, design_map.n_cells) == (30, 90))
    checks.add_error('filter rows sum to 1', np.max(np.abs(design_map.filtered(np.ones(30)) - 1.0)), 1e-12)
    density = np.random.default_rng(5).uniform(0.1, 0.9, 30)
    columns = design_map.filtered(density).reshape(30, heights)
    checks.add_error('same along z', np.max(np.ptp(columns, axis=1)), 0.0)
    checks.add_error('the planar filter', np.max(np.abs(columns[:, 0] - planar.filtered(density))), 1e-12)

    weights = np.random.default_rng(6).normal(size=90)

    def objective(values):
        return float(np.sum(weights * np.sin(design_map.permittivity(values))))

    gradient = design_map.density_gradient(density, weights * np.cos(design_map.permittivity(density)))
    differences = np.array([(objective(density + step) - objective(density - step)) / (2.0 * _STEP)
                            for step in _STEP * np.eye(30)])
    checks.add_error('chain rule', np.linalg.norm(differences - gradient) / np.linalg.norm(gradient), _CHAIN_TOLERANCE)
    solid = density > 0.5
    binary = design_map.set_binary(solid)
    checks.add('a finished design is written unfiltered',
               np.array_equal(design_map.permittivity(binary).reshape(30, heights)[:, 1], np.where(solid, 12.0, 2.0)))
    return checks.result()


# ---- outline and export ----
def _layout_spec():
    """A 1.2 x 1.2 um window with a 0.3 um guide along x and a 0.8 um design square over its middle."""
    return ModelSpec(
        title='Self-test: design layer', domain=DomainSpec(size_x=1.2e-6, size_y=1.2e-6),
        geometry=[GeometrySpec('guide', 'rectangle', {'x0': 0.0, 'y0': 0.45e-6, 'x1': 1.2e-6, 'y1': 0.75e-6}),
                  GeometrySpec('block', 'rectangle', {'x0': 0.2e-6, 'y0': 0.2e-6, 'x1': 1.0e-6, 'y1': 1.0e-6})],
        materials=[MaterialSpec('core', properties={'eps_r': 12.0}, selection=['guide'])],
        physics=[PhysicsSpec('em', 'em_fdfd_ez', features=[FeatureSpec('design', 'design_region', ['block'], {})])])


def _check_outline(_results):
    import tempfile
    from pathlib import Path

    from ..core.design_layout import design_outline
    from ..io.fab_export import write_layout
    from ..io.fab_import import read_layout
    from .fab_layout import plane_layout
    from .polygon_booleans import as_ring, boolean, ring_area
    checks = SubChecks()

    def area(rings):
        return boolean([[as_ring(ring) for ring in rings]]).area()

    edges = _CELL * np.arange(61)
    disc = design_outline(edges, edges, _radial(60, (610e-9, 590e-9), 400e-9), 0.5)
    checks.add_relative('disc area', area(disc), math.pi * 400e-9 ** 2, _AREA_TOLERANCE, loops=len(disc))
    ring = design_outline(edges, edges, _radial(60, (610e-9, 590e-9), 400e-9, 150e-9), 0.5)
    checks.add_relative('ring area', area(ring), math.pi * (400e-9 ** 2 - 150e-9 ** 2), _AREA_TOLERANCE)
    checks.add('ring: an outer loop and a hole', sorted(ring_area(loop) > 0.0 for loop in ring) == [False, True])
    full = design_outline(edges, edges, np.ones((60, 60)), 0.5)
    checks.add_relative('a filled box ends on its rim', area(full), (60 * _CELL) ** 2, 1e-9)

    block = 0.2e-6 + _CELL * np.arange(41)
    design = {'x_edges': block, 'y_edges': block, 'threshold': 0.5,
              'density': _radial(40, (0.4e-6, 0.4e-6), 0.3e-6, 0.12e-6)}
    layout = plane_layout(_layout_spec(), {}, designs=(('em', 'design', design),))
    areas = {layer.name: area(layer.loops) for layer in layout.layers}
    expected = math.pi * (0.3e-6 ** 2 - 0.12e-6 ** 2)
    checks.add('layers', list(areas) == ['core', 'em.design'], list(areas))
    checks.add_relative('guide without the design region', areas.get('core', math.nan), 0.4e-6 * 0.3e-6, 1e-9)
    checks.add_relative('design layer', areas.get('em.design', math.nan), expected, _AREA_TOLERANCE)
    with tempfile.TemporaryDirectory(prefix='open_sol_design_') as folder:
        path = Path(folder) / 'design.gds'
        write_layout(layout, path, database_unit=1e-11, layer_numbers={'core': 1, 'em.design': 2})
        read, _ = read_layout(path)
    read_areas = {layer.name: area(layer.loops) for layer in read.layers}
    checks.add_relative('design layer read back from GDSII', read_areas.get('2/0', math.nan),
                        areas.get('em.design', math.nan), 1e-3)
    shifted = {**design, 'x_edges': block - 0.4e-6}
    checks.add_raises('a design of another geometry',
                      lambda: plane_layout(_layout_spec(), {}, designs=(('em', 'design', shifted),)))
    return checks.result()


# ---- a design run ----
def _spreader_spec():
    return ModelSpec(
        title='Self-test: heat spreader with a minimum width and gap',
        domain=DomainSpec(size_x=_PLATE, size_y=_PLATE),
        geometry=[GeometrySpec('sink', 'rectangle', dict(_SINK))],
        materials=[MaterialSpec('solid', properties={'k': 1.0}, selection=['all'])],
        physics=[PhysicsSpec('heat', 'heat', settings={'T0': 300.0}, features=[
            FeatureSpec('source', 'heat_source', ['all'], {'Q': 1e9}),
            FeatureSpec('sink', 'fixed_temperature_domain', ['sink'], {'temperature': 300.0}),
            FeatureSpec('design', 'design_region', ['all'],
                        {'value_min': 1.0, 'value_max': 100.0, 'penalty': 3.0, 'initial_density': 0.5,
                         'filter_radius': _PLATE_LENGTH, 'projection_beta': 6.0, 'projection_eta': 0.5,
                         'material_cost': 100.0}),
            FeatureSpec('mean_rise', 'adjoint_objective', ['all'],
                        {'quantity': 'p_norm', 'exponent': 1.0, 'weight': -1.0})])],
        mesh=MeshSpec(mode='uniform', dx=_PLATE_CELL),
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=OPTIMIZATION_STUDY, settings={
            'max_iterations': 8, 'tolerance': 0.0, 'live_update_hz': 0.0, 'minimum_width': _PLATE_LENGTH,
            'minimum_gap': _PLATE_LENGTH, 'length_scale_iterations': 10}))


def _check_spreader(results_by_name):
    from .fab_layout import plane_layout
    results = results_by_name['spreader']
    summary = results.summary()['optimization']
    record = summary['length_scale']
    design = results.result('heat', 'design')
    checks = SubChecks()
    checks.add('constraint no worse than at the start or satisfied',
               record['constraint_final'] <= max(record['constraint_initial'], 0.05), record['constraint_final'],
               start=record['constraint_initial'])
    checks.add('finished design passes', record['passed'] and design['lengths_passed'],
               [record['minimum_width'], record['minimum_gap']], n_violations=record['n_violations'])
    checks.add('J better than the initial design', summary['objective_final'] > summary['objective_initial'],
               [summary['objective_initial'], summary['objective_final']])
    if record['cleaned']:
        checks.add_error('a cleaned design is 0 / 1', design['final_grayness'], 0.0)
    layout = plane_layout(_spreader_spec(), {}, designs=(('heat', 'design', design['layout']),))
    checks.add('the design is a layer', 'heat.design' in [layer.name for layer in layout.layers], layout.notes)
    return checks.result(length_scale=record)


LENGTH_SCALE_SELFTEST_CASES = (
    SelfTestCase(
        name='mma_cantilever',
        label='Method of moving asymptotes: five-segment cantilever',
        description='CPU, no run: core.mma minimises 0.0624 sum x_i under 61 / x1^3 + 37 / x2^3 + 19 / x3^3 + 7 / x4^3 '
                    '+ 1 / x5^3 <= 1, 1 <= x <= 10, from x = 5 (Svanberg 1987). Stationarity gives x_i ~ a_i^(1/4) and '
                    f'the minimum 0.0624 (sum a_i^(1/4))^(4/3) = 1.33996. After {_BEAM_ITERATIONS} iterations the '
                    f'weight and the constraint must match within {_BEAM_TOLERANCE:g} (uncalibrated: MMA settles '
                    'linearly) and the segments within 1 %.',
        specs=lambda: {}, check=_check_beam),
    SelfTestCase(
        name='length_scale_constraint',
        label='Length-scale constraint: threshold, gradient and signs',
        description='CPU, no run (core.length_scale). The ridge density of a strip as wide as the filter radius '
                    'against its closed form (cone integral); the gradient of both constraints on a graded, masked '
                    '12 x 10 design of random densities against central differences (step 1e-6, 4 directions, relative '
                    f'{_GRADIENT_TOLERANCE:g}); the constraint is negative for 160 nm lines and gaps at a request of '
                    '100 nm (filter 100 nm, 20 nm cells, beta 32) and positive for an 80 nm line (width) or slot (gap) '
                    'alone.',
        specs=lambda: {}, check=_check_constraint),
    SelfTestCase(
        name='design_length_measure',
        label='Measured minimum width and gap of synthetic designs',
        description='CPU, no run (core.length_scale.measure_lengths): on 20 nm cells, 100 nm lines with 140 nm gaps, a '
                    'disc and a square of 200 nm (their corners and rounding are no violations), a neck of two cells '
                    'between blocks, half a gap against the rim (none), against a mirror plane (twice its width) and '
                    'against fixed structure outside the design must come out within one cell, the stated resolution; '
                    'a request of 130 nm must fail the 100 nm lines.',
        specs=lambda: {}, check=_check_measure),
    SelfTestCase(
        name='design_cleanup',
        label='Clean-up of a design with too thin and too close parts',
        description='CPU, no run (core.length_scale.cleaned_design): a design with a gap, a line and a neck of two '
                    'cells fails a request of five cells; the cleaned 0 / 1 design must pass the same measurement, '
                    'lose the line and keep the inside of the wide blocks and the empty space.',
        specs=lambda: {}, check=_check_cleanup),
    SelfTestCase(
        name='extruded_design_map',
        label='Extruded design densities: filter, chain rule, finished design',
        description='CPU, no run (core.design_density.DesignMap.extruded): 6 x 5 graded columns of 3 cells. Filter '
                    'rows sum to 1, the values are equal along z and equal those of the planar 2D map (1e-12); the '
                    f'gradient per column matches central differences ({_CHAIN_TOLERANCE:g}); a fixed 0 / 1 design is '
                    'written as it is.',
        specs=lambda: {}, check=_check_extruded),
    SelfTestCase(
        name='design_outline_export',
        label='Outline of a density design and its GDSII layer',
        description='CPU, no run: the outline (core.design_layout) of a radial density gives the area of a disc and of '
                    f'a ring with its hole within {_AREA_TOLERANCE:g} (20 nm cells, radii 400 / 150 nm), a filled '
                    'design ends exactly on its rim; model.fab_layout makes it a layer of its own beside a guide whose '
                    'part under the design region is left out, the GDSII file read back holds the same area within '
                    '1e-3 (grid 10 pm), and a design that does not cover the region of the model is refused.',
        specs=lambda: {}, check=_check_outline),
    SelfTestCase(
        name='spreader_length_scale',
        label='Heat spreader design with a minimum width and gap',
        description='CPU: a 1 x 1 mm heat plate (25 x 25 cells) as design region with a material cost, 8 L-BFGS-B '
                    'iterations, then up to 10 MMA iterations with a minimum width and gap of 3 cells (filter radius 3 '
                    'cells, beta 6). The constraint must not end worse than it started unless satisfied, the finished '
                    'design must pass the length check (after its clean-up if that was needed: then 0 / 1), J must '
                    'beat the initial design, and the design must export as a layer.',
        specs=lambda: {'spreader': _spreader_spec()}, check=_check_spreader, max_wall_time=300.0),
)
