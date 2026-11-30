"""Self-tests of the diffusion adjoint (core.fv_adjoint) and of the optimization study on the diffusion physics: the
adjoint dJ/d density of heat (planar, axisymmetric), electric_currents and electrostatics models against central
differences of re-solved models (CPU), the material-cost fill gradient, and a small heat-spreader design run."""
import math

import numpy as np

from ..core.constants import AXISYMMETRIC
from .schema import OPTIMIZATION_STUDY, SelfTestCase
from .selftest_helpers import SubChecks
from .spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                   SolverDefaultsSpec, StudySpec)

# diffusion_adjoint_gradient: a 1.0 x 0.8 mm window of 50 um cells (20 x 16); a heater / probe block, a design block
# beside it and a small held block touching the design (held-free faces inside the design); random densities in
# [0.2, 0.8]; per model _DIRECTIONS central differences of step _STEP along random directions. Material arrays are
# float32: the step keeps their rounding (~6e-8 relative per cell) well below the tolerance.
_SIZE = (1.0e-3, 0.8e-3)       # m
_CELL = 5e-5                   # m
_HEATER = {'x0': 0.2e-3, 'y0': 0.3e-3, 'x1': 0.4e-3, 'y1': 0.5e-3}
_DESIGN = {'x0': 0.45e-3, 'y0': 0.1e-3, 'x1': 0.85e-3, 'y1': 0.7e-3}
_HELD = {'x0': 0.85e-3, 'y0': 0.35e-3, 'x1': 0.95e-3, 'y1': 0.45e-3}
_DESIGN_SHAPE = {'filter_radius': 1e-4, 'projection_beta': 3.0, 'projection_eta': 0.45, 'penalty': 3.0,
                 'initial_density': 0.5, 'material_cost': 0.0}
_STEP = 2e-3
_DIRECTIONS = 3
_GRADIENT_TOLERANCE = 1e-3     # relative, directional derivative vs central difference
_FILL_STEP = 1e-6
_FILL_TOLERANCE = 1e-6

# heat_topology_spreader: a 1 x 1 mm plate of 40 um cells (25 x 25) heated uniformly, cooled only by a held block on
# the middle of x_lo; the whole plate is the design (k 1 .. 100 W/(m K), SIMP 3, from density 0.3); the objective is
# the mean |T - T0| (p_norm, exponent 1) with weight -1. Without a material cost the optimum fills the plate, so the
# mean rise must fall well within a few iterations.
_PLATE = 1.0e-3
_PLATE_CELL = 4e-5
_SINK = {'x0': 0.0, 'y0': 0.44e-3, 'x1': 0.08e-3, 'y1': 0.56e-3}
_PLATE_Q = 1e9                 # W/m^3
_SPREADER_ITERATIONS = 6
_REQUIRED_RISE_RATIO = 0.7     # final / initial mean rise at most (not yet confirmed by a run)


def _rectangle(name, values):
    return GeometrySpec(name, 'rectangle', dict(values))


def _design_values(value_min, value_max):
    return {'value_min': value_min, 'value_max': value_max, **_DESIGN_SHAPE}


def _objectives():
    """Mean over the heater block (weight 1) and the p-norm rise over the window (weight 0.3, exponent 6)."""
    return [FeatureSpec('mean_heater', 'adjoint_objective', ['heater'], {'quantity': 'mean', 'weight': 1.0}),
            FeatureSpec('hot_spot', 'adjoint_objective', ['all'],
                        {'quantity': 'p_norm', 'exponent': 6.0, 'weight': 0.3})]


def _model(title, physics_type, settings, material, features):
    return ModelSpec(
        title=title, domain=DomainSpec(size_x=_SIZE[0], size_y=_SIZE[1]),
        geometry=[_rectangle('heater', _HEATER), _rectangle('design', _DESIGN), _rectangle('held', _HELD)],
        materials=[MaterialSpec('solid', properties=material, selection=['all'])],
        physics=[PhysicsSpec('p', physics_type, settings=settings, features=features)],
        mesh=MeshSpec(mode='uniform', dx=_CELL),
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=OPTIMIZATION_STUDY, settings={'max_iterations': 1, 'live_update_hz': 0.0}))


def _heat_spec(geometry):
    """Heat: y_lo held at 300 K (Dirichlet), x_hi convection to 290 K (Robin), a heated block, a held block at 295 K
    beside the design, k 5 W/(m K) outside the design (0.5 .. 50 inside)."""
    return _model(f'Self-test: heat adjoint gradient ({geometry})', 'heat', {'geometry': geometry, 'T0': 300.0},
                  {'k': 5.0}, [
                      FeatureSpec('base', 'temperature', ['y_lo'], {'temperature': 300.0}),
                      FeatureSpec('cooling', 'convection', ['x_hi'], {'h': 2e4, 'T_ext': 290.0}),
                      FeatureSpec('source', 'heat_source', ['heater'], {'Q': 5e9}),
                      FeatureSpec('held', 'fixed_temperature_domain', ['held'], {'temperature': 295.0}),
                      FeatureSpec('design', 'design_region', ['design'], _design_values(0.5, 50.0)),
                      *_objectives()])


def _potential_spec(physics_type, material, value_min, value_max):
    """electric_currents / electrostatics: x_lo at 1 V, x_hi at 0 V, the held block a terminal at 0.3 V."""
    return _model(f'Self-test: {physics_type} adjoint gradient', physics_type, {}, material, [
        FeatureSpec('anode', 'voltage', ['x_lo'], {'voltage': 1.0}),
        FeatureSpec('cathode', 'voltage', ['x_hi'], {'voltage': 0.0}),
        FeatureSpec('held', 'terminal', ['held'], {'voltage': 0.3}),
        FeatureSpec('design', 'design_region', ['design'], _design_values(value_min, value_max)),
        *_objectives()])


_GRADIENT_MODELS = {
    'heat planar': lambda: _heat_spec('planar'),
    'heat axisymmetric': lambda: _heat_spec(AXISYMMETRIC),
    'electric_currents': lambda: _potential_spec('electric_currents', {'sigma_dc': 1e5}, 1e3, 1e6),
    'electrostatics': lambda: _potential_spec('electrostatics', {'eps_dc': 3.0}, 1.0, 10.0),
}


def _gradient_record(spec, rng):
    """(worst relative deviation of the adjoint directional derivatives from central differences, J of the
    sensitivity minus J of the objectives, details) of one model: built, densities set, solved through the
    optimization hooks (solve_design / eps_sensitivity)."""
    from .builder import build
    session = build(spec, log=lambda level, message: None)
    try:
        solver = session.sim.physics['p']
        region = solver.design_regions[0]

        def objective(density):
            region.set_density(density)
            solver.materials_changed(region.array_names)
            solver.solve_design()
            return sum(item.weight * value for item, value in solver.objective_values())

        density = rng.uniform(0.2, 0.8, region.n_cells)
        value = objective(density)
        sensitivity = solver.eps_sensitivity()
        eps_gradient = sum(region.gather(sensitivity.cell_gradients[name]) for name in region.array_names)
        gradient = region.density_gradient(eps_gradient)
        worst, ratios = 0.0, []
        for _ in range(_DIRECTIONS):
            direction = rng.normal(size=region.n_cells)
            direction /= np.max(np.abs(direction))
            difference = (objective(density + _STEP * direction) - objective(density - _STEP * direction)) / (
                2.0 * _STEP)
            ratio = float(gradient @ direction) / difference
            ratios.append(ratio)
            worst = max(worst, abs(ratio - 1.0))
        return worst, abs(sensitivity.objective - value), {'objective': value, 'derivative_ratios': ratios,
                                                            'design_cells': region.n_cells}
    finally:
        session.close()


def _fill_gradient_error():
    """Worst relative deviation of DesignMap.fill_gradient from central differences of fill_fraction (graded cells,
    filter and projection)."""
    from ..core.design_density import DesignMap
    rng = np.random.default_rng(5)
    widths_x, widths_y = rng.uniform(16e-9, 24e-9, 20), rng.uniform(16e-9, 24e-9, 18)
    centres_x, centres_y = np.cumsum(widths_x) - 0.5 * widths_x, np.cumsum(widths_y) - 0.5 * widths_y
    cell_i, cell_j = (index.ravel() for index in np.meshgrid(np.arange(2, 18), np.arange(3, 15), indexing='ij'))
    design = DesignMap(cell_i, cell_j, centres_x, centres_y, widths_x, widths_y, 1.0, 10.0, filter_radius=45e-9,
                       projection_beta=4.0, projection_eta=0.4, penalty=3.0)
    density = rng.uniform(0.1, 0.9, design.n_cells)
    gradient = design.fill_gradient(density)
    worst = 0.0
    for _ in range(_DIRECTIONS):
        direction = rng.normal(size=design.n_cells)
        difference = (design.fill_fraction(density + _FILL_STEP * direction)
                      - design.fill_fraction(density - _FILL_STEP * direction)) / (2.0 * _FILL_STEP)
        worst = max(worst, abs(float(gradient @ direction) / difference - 1.0))
    return worst


def _check_gradients(_results):
    """Sub-checks per model: the adjoint directional derivative within _GRADIENT_TOLERANCE of the central
    difference, and eps_sensitivity's J equal to the objectives' sum; plus the fill-fraction gradient."""
    rng = np.random.default_rng(23)
    checks = SubChecks()
    details = {}
    for label, make_spec in _GRADIENT_MODELS.items():
        worst, objective_gap, record = _gradient_record(make_spec(), rng)
        details[label] = record
        checks.add_error(f'{label} gradient', worst, _GRADIENT_TOLERANCE)
        checks.add_error(f'{label} objective', objective_gap / max(abs(record['objective']), 1e-30), 1e-12)
    checks.add_error('fill fraction gradient', _fill_gradient_error(), _FILL_TOLERANCE)
    return checks.result(models=details)


def _spreader_spec():
    """The heat_topology_spreader plate (cpu)."""
    return ModelSpec(
        title='Self-test: heat spreader topology optimisation',
        domain=DomainSpec(size_x=_PLATE, size_y=_PLATE),
        geometry=[_rectangle('sink', _SINK)],
        materials=[MaterialSpec('solid', properties={'k': 1.0}, selection=['all'])],
        physics=[PhysicsSpec('heat', 'heat', settings={'T0': 300.0}, features=[
            FeatureSpec('source', 'heat_source', ['all'], {'Q': _PLATE_Q}),
            FeatureSpec('sink', 'fixed_temperature_domain', ['sink'], {'temperature': 300.0}),
            FeatureSpec('design', 'design_region', ['all'],
                        {'value_min': 1.0, 'value_max': 100.0, 'penalty': 3.0, 'initial_density': 0.3,
                         'filter_radius': 2.0 * _PLATE_CELL, 'projection_beta': 0.0, 'projection_eta': 0.5,
                         'material_cost': 0.0}),
            FeatureSpec('mean_rise', 'adjoint_objective', ['all'],
                        {'quantity': 'p_norm', 'exponent': 1.0, 'weight': -1.0})])],
        mesh=MeshSpec(mode='uniform', dx=_PLATE_CELL),
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=OPTIMIZATION_STUDY, settings={'max_iterations': _SPREADER_ITERATIONS, 'tolerance': 0.0,
                                                           'live_update_hz': 0.0}))


def _check_spreader(results_by_name):
    """Mean rise ratio final / initial (J = -mean rise) at most _REQUIRED_RISE_RATIO, J never falling between
    accepted iterations, the summary optimization record and a design_density field in [0, 1]."""
    results = results_by_name['spreader']
    history = results.result('heat', 'design')
    objectives = np.asarray(history['series']['objective'], dtype=np.float64)
    density = np.asarray(results.field('heat.design_density').values, dtype=np.float64)
    checks = SubChecks()
    ratio = float(objectives[-1] / objectives[0]) if objectives[0] < 0.0 else math.nan
    checks.add_bound('mean rise ratio', ratio, _REQUIRED_RISE_RATIO, history=objectives.tolist())
    checks.add('J monotone', bool(np.all(np.diff(objectives) >= -1e-9 * np.abs(objectives[:-1]))))
    checks.add('summary optimization', bool((results.summary().get('optimization') or {}).get('iterations')))
    checks.add('design density in [0, 1]', bool(density.min() >= 0.0 and density.max() <= 1.0),
               [float(density.min()), float(density.max())])
    return checks.result(mean_density=history['mean_density'], fill_fraction=history['fill_fraction'])


DIFFUSION_ADJOINT_SELFTEST_CASES = (
    SelfTestCase(
        name='diffusion_adjoint_gradient',
        label='Diffusion adjoint gradients (heat, currents, electrostatics)',
        description='CPU only: four 1.0 x 0.8 mm models of 50 um cells built with an optimization study but not run - '
                    'heat planar and axisymmetric (y_lo Dirichlet 300 K, x_hi convection to 290 K, a heated block, a '
                    'held block at 295 K touching the design), electric_currents and electrostatics (x_lo 1 V, x_hi 0 '
                    'V, a terminal block at 0.3 V touching the design). A design_region (filter 100 um, beta 3, eta '
                    '0.45, SIMP 3) sits beside the heated block; objectives: the mean over the block (weight 1) and the '
                    'p-norm rise over the window (exponent 6, weight 0.3). At random densities in [0.2, 0.8] the '
                    'adjoint directional derivative (core.fv_adjoint: one adjoint solve, face-conductance partials '
                    'through the Dirichlet, Robin, held-free and interior faces, the axisymmetric metric, the EPS0 '
                    'scale of eps_dc, then the filter / projection / SIMP chain) must match central differences of '
                    're-solved models (step 2e-3, 3 directions) within 1e-3 relative, and eps_sensitivity J equal the '
                    'objectives. Also the material-cost fill_fraction gradient against central differences (1e-6).',
        specs=lambda: {},
        check=_check_gradients),
    SelfTestCase(
        name='heat_topology_spreader',
        label='Heat spreader topology optimisation',
        description=f'A 1 x 1 mm heat plate (40 um cells, cpu) under a uniform 1e9 W/m^3 source, cooled only by a '
                    f'held 300 K block on the middle of x_lo, is one design region (k 1 .. 100 W/(m K), SIMP 3, '
                    f'filter 80 um, initial density 0.3); the optimization study ({_SPREADER_ITERATIONS} iterations, '
                    f'tolerance 0) maximises -mean |T - T0| (p_norm, exponent 1). Without a material cost the '
                    f'design fills the plate, so the final mean rise must be at most 0.7 of the initial one (not yet '
                    f'confirmed by a run). Sub-checks: that ratio, J monotone over accepted iterations, the summary '
                    f'optimization record and design_density in [0, 1]. It pins the study loop on a diffusion physics '
                    f'(design writes, solve_design, eps_sensitivity, the design_density field).',
        specs=lambda: {'spreader': _spreader_spec()},
        check=_check_spreader,
        max_wall_time=600.0),
)
