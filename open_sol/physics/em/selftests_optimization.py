"""Self-tests of the optimization study (C7): the design-density chain rule against finite differences (CPU) and a
small em_fdfd_ez waveguide-gap design that must raise its transmission objective (model run); the
waveguide_bend_optimization template."""
import math

import numpy as np

from ...model.schema import OPTIMIZATION_STUDY, SelfTestCase
from ...model.selftest_helpers import vertical_line
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)
from .selftests_adjoint import _ADJOINT_CELL, _ADJOINT_SLAB_Y
from .selftests_fdfd import cpu_specs
from .selftests_mode_ports import _SILICA_EPS_R, _SILICON_EPS_R, _SLAB_CELL, _SLAB_SIZE

_PHYSICS_NAME = 'em'

# em_fdfd_design_chain_rule: a disk of design cells on a graded 24 x 20 grid (16-24 nm cells), per configuration
# (filter radius [m], projection beta, eta); objective F = sum(c eps + d eps^2 / 24) with random c, d.
_CHAIN_CONFIGURATIONS = ((55e-9, 6.0, 0.45), (0.0, 0.0, 0.5))
_CHAIN_STEP = 1e-6            # density step of the central differences
_CHAIN_DIRECTIONS = 4         # random directions per configuration
_CHAIN_TOLERANCE = 1e-6       # relative
# optimization_eta_gradient: per configuration (filter radius [m], projection beta, eta) on every cell of an 18 x 16
# block; dF/d eta against central differences in eta
_ETA_CONFIGURATIONS = ((55e-9, 6.0, 0.45), (0.0, 12.0, 0.6), (40e-9, 2.0, 0.3))
_ETA_STEP = 1e-6
_ETA_TOLERANCE = 1e-6

# em_fdfd_topology_gap: the 4 x 2 um all-CPML box, 40 nm mesh and 0.28 um silicon slab of em_fdfd_adjoint_gradient
# (10,400 unknowns), cut by a 0.8 um silica gap (x 1.6..2.4 um) that is the design region over y 0.72..1.32 um (20 x 15
# cells). Mode source (mode 1, +x, 1 W/m) at x = 1.02 um, objective = mode_power_positive of mode 1 at x = 3.02 um
# (both full height, at cell centres).
_GAP_X = (1.6e-6, 2.4e-6)          # m
_DESIGN_Y = (0.72e-6, 1.32e-6)     # m
_SOURCE_X = 1.02e-6                # m
_OUTPUT_X = 3.02e-6                # m
_WAVELENGTH = 1.55e-6              # m
_FILTER_RADIUS = 100e-9            # m, 2.5 cells
# on 20 nm cells J / J0 = 1.50 at iteration 4, 1.88 at 6 and 2.38 at 8; the first L-BFGS-B step has unit length over all
# densities, so fewer design cells rise faster
_MAX_ITERATIONS = 8
_REQUIRED_GAIN = 1.5               # J_final / J_initial at least
_DESIGN_FEATURE = 'design'
_OBJECTIVE_FEATURE = 'transmission'
# em_fdfd_robust_gap: the gap model with projection beta 4 from density 0.3, robust 'mean' over eta 0.5 -/+ 0.15
_ROBUST_ITERATIONS = 3
_ROBUST_BETA = 4.0
_ROBUST_SHIFT = 0.15

# waveguide_bend_optimization template: 3 x 3 um all-CPML box, uniform 20 nm mesh (window cell k spans [20 k, 20 (k +
# 1)] nm: strip edges on cell faces, lines at cell centres). The 0.28 um silicon strip of the slab tests enters along +x
# at y 1.46..1.74 um and leaves along +y at x 1.46..1.74 um; the 1.2 um square between them (x, y 1.0..2.2 um, 60 x 60
# cells) is the design region. Source at x = 0.51 um, objective = mode 1 power toward +y at y = 2.61 um.
BEND_LABEL = 'Waveguide bend optimization'
BEND_DESCRIPTION = (
    'EM FDFD (E_z) at 1.55 um, optimization study: a 0.28 um silicon strip in silica turns by 90 degrees inside a 1.2 x '
    '1.2 um design region (density from silica to silicon, filter radius 80 nm, tanh projection reaching beta 8 by a '
    'continuation over 3 stages: beta 2, 4, 8, at most 25 L-BFGS-B iterations each). Objective: the mode 1 power '
    'leaving along +y (mode_power_positive). The design_density field is stored per iteration; the design_region '
    'result shows J and the grayness versus iteration.')
BEND_SUMMARY = ('Lets the optimiser shape a compact 90 degree bend between two silicon waveguides at 1550 nm: the '
                'material of a small square is changed cell by cell to send the most light into the output waveguide.')
_BEND_SIZE = 3.0e-6                # m, square domain
_BEND_DESIGN = (1.0e-6, 2.2e-6)    # m, x and y range of the design square
_BEND_STRIP = (1.46e-6, 1.74e-6)   # m, input strip y range = output strip x range
_BEND_SOURCE_X = 0.51e-6           # m
_BEND_OUTPUT_Y = 2.61e-6           # m


def _graded_grid(rng, n_cells):
    """(centres, widths) float64 of n_cells cells of random width 16-24 nm from 0."""
    widths = rng.uniform(16e-9, 24e-9, n_cells)
    return np.cumsum(widths) - 0.5 * widths, widths


def _check_chain_rule(results_by_name):
    """Per configuration: dJ/d rho of DesignMap.density_gradient vs central differences of F(eps(rho)) along random
    directions, and filter rows summing to one; measured = error = worst relative deviation / tolerance."""
    from ...core.design_density import DesignMap
    rng = np.random.default_rng(7)
    x_centres, x_widths = _graded_grid(rng, 24)
    y_centres, y_widths = _graded_grid(rng, 20)
    cell_i, cell_j = np.meshgrid(np.arange(3, 21), np.arange(2, 18), indexing='ij')
    inside = (cell_i - 12) ** 2 + (cell_j - 10) ** 2 <= 64
    cell_i, cell_j = cell_i[inside], cell_j[inside]
    details, errors = {'n_cells': int(cell_i.size)}, {}
    for radius, beta, eta in _CHAIN_CONFIGURATIONS:
        label = f'radius {radius * 1e9:g} nm, beta {beta:g}'
        design = DesignMap(cell_i, cell_j, x_centres, y_centres, x_widths, y_widths, _SILICA_EPS_R, _SILICON_EPS_R,
                           filter_radius=radius, projection_beta=beta, projection_eta=eta)
        linear, quadratic = rng.normal(size=design.n_cells), rng.normal(size=design.n_cells)

        def objective(density):
            eps = design.permittivity(density)
            return float(np.sum(linear * eps + quadratic * eps ** 2 / 24.0))

        density = rng.uniform(0.1, 0.9, design.n_cells)
        eps = design.permittivity(density)
        gradient = design.density_gradient(density, linear + quadratic * eps / 12.0)
        worst = 0.0
        for _ in range(_CHAIN_DIRECTIONS):
            direction = rng.normal(size=design.n_cells)
            finite_difference = (objective(density + _CHAIN_STEP * direction)
                                 - objective(density - _CHAIN_STEP * direction)) / (2.0 * _CHAIN_STEP)
            worst = max(worst, abs(float(gradient @ direction) / finite_difference - 1.0))
        partition = float(np.max(np.abs(design.filtered(np.full(design.n_cells, 0.3)) - 0.3)))
        errors[label] = max(worst, partition) / _CHAIN_TOLERANCE
        details[label] = {'gradient_relative_error': worst, 'filter_partition_error': partition}
    worst_item = max(errors, key=lambda item: errors[item])
    details.update(normalized_errors=errors, worst_item=worst_item)
    worst = errors[worst_item]
    return {'measured': worst, 'expected': 0.0, 'error': worst, 'tolerance': 1.0, 'details': details}


def _check_eta_gradient(results_by_name):
    """Per projected configuration: DesignMap.eta_gradient vs central differences of F(eps(rho; eta)) in eta, and NaN
    without a projection; measured = error = worst relative deviation / tolerance."""
    from ...core.design_density import DesignMap
    rng = np.random.default_rng(11)
    x_centres, x_widths = _graded_grid(rng, 24)
    y_centres, y_widths = _graded_grid(rng, 20)
    cell_i, cell_j = np.meshgrid(np.arange(3, 21), np.arange(2, 18), indexing='ij')
    cell_i, cell_j = cell_i.ravel(), cell_j.ravel()
    details, errors = {'n_cells': int(cell_i.size)}, {}
    for radius, beta, eta in _ETA_CONFIGURATIONS:
        label = f'radius {radius * 1e9:g} nm, beta {beta:g}, eta {eta:g}'
        design = DesignMap(cell_i, cell_j, x_centres, y_centres, x_widths, y_widths, _SILICA_EPS_R, _SILICON_EPS_R,
                           filter_radius=radius, projection_beta=beta, projection_eta=eta)
        linear, quadratic = rng.normal(size=design.n_cells), rng.normal(size=design.n_cells)
        density = rng.uniform(0.05, 0.95, design.n_cells)

        def objective(threshold):
            design.projection_eta = threshold
            eps = design.permittivity(density)
            return float(np.sum(linear * eps + quadratic * eps ** 2 / 24.0))

        finite_difference = (objective(eta + _ETA_STEP) - objective(eta - _ETA_STEP)) / (2.0 * _ETA_STEP)
        design.projection_eta = eta
        eps = design.permittivity(density)
        gradient = design.eta_gradient(density, linear + quadratic * eps / 12.0)
        deviation = abs(gradient / finite_difference - 1.0)
        errors[label] = deviation / _ETA_TOLERANCE
        details[label] = {'eta_gradient': gradient, 'finite_difference': finite_difference,
                          'relative_error': deviation}
    unprojected = DesignMap(cell_i, cell_j, x_centres, y_centres, x_widths, y_widths, _SILICA_EPS_R, _SILICON_EPS_R)
    no_projection = unprojected.eta_gradient(np.full(unprojected.n_cells, 0.5), np.ones(unprojected.n_cells))
    errors['nan without projection'] = 0.0 if math.isnan(no_projection) else math.inf
    details['unprojected_eta_gradient'] = no_projection
    worst_item = max(errors, key=lambda item: errors[item])
    details.update(normalized_errors=errors, worst_item=worst_item)
    worst = errors[worst_item]
    return {'measured': worst, 'expected': 0.0, 'error': worst, 'tolerance': 1.0, 'details': details}


def _robust_gap_spec():
    """The gap model with a projected design region (beta 4, initial density 0.3) and a robust 'mean' study of
    _ROBUST_ITERATIONS iterations."""
    spec = _gap_spec()
    physics = spec.physics[0]
    for feature in physics.features:
        if feature.name == _DESIGN_FEATURE:
            feature.params.update(initial_density=0.3, projection_beta=_ROBUST_BETA)
    spec.study.settings.update(max_iterations=_ROBUST_ITERATIONS, robust='mean', robust_eta_shift=_ROBUST_SHIFT)
    spec.title = 'Self-test: robust em_fdfd_ez topology optimisation of a waveguide gap'
    return spec


def _check_robust_gap(results_by_name):
    """Robust 'mean' run: three different scenario objectives, objective_final = their mean, a finite eta sensitivity in the summary and the design_region result, and J raised
    over the run."""
    from ...model.selftest_helpers import SubChecks
    results = results_by_name['robust_gap']
    optimization = results.summary().get('optimization') or {}
    scenarios = optimization.get('scenario_objectives') or {}
    history = results.result(_PHYSICS_NAME, _DESIGN_FEATURE)
    objectives = np.asarray(history['series']['objective'], dtype=np.float64)
    checks = SubChecks()
    checks.add('three scenarios', sorted(scenarios) == ['dilated', 'eroded', 'nominal'], sorted(scenarios))
    if len(scenarios) == 3:
        mean = float(np.mean(list(scenarios.values())))
        checks.add_relative('objective_final is the scenario mean', optimization.get('objective_final'), mean, 1e-12)
        checks.add('scenarios differ', len({float(value) for value in scenarios.values()}) == 3, scenarios)
    sensitivities = optimization.get('eta_sensitivities') or []
    checks.add('eta sensitivity finite', len(sensitivities) == 1 and all(map(math.isfinite, sensitivities)),
               sensitivities)
    checks.add_relative('result eta_sensitivity = summary', history['eta_sensitivity'],
                        sensitivities[0] if sensitivities else math.nan, 1e-12)
    checks.add_bound('robust J raised', float(objectives[-1] / objectives[0]) if objectives[0] > 0.0 else math.nan,
                     1.0, at_least=True, history=objectives.tolist())
    return checks.result(optimization=optimization)


def _gap_spec():
    """Slab cut by the design gap: mode source, transmission objective, design region (initial density 0)."""
    size_x, size_y = _SLAB_SIZE
    y_lo, y_hi = _ADJOINT_SLAB_Y
    gap_lo, gap_hi = _GAP_X
    design_lo, design_hi = _DESIGN_Y
    return ModelSpec(
        title='Self-test: em_fdfd_ez topology optimisation of a waveguide gap',
        domain=DomainSpec(size_x=size_x, size_y=size_y),
        geometry=[GeometrySpec('input_slab', 'rectangle', {'x0': 0.0, 'y0': y_lo, 'x1': gap_lo, 'y1': y_hi}),
                  GeometrySpec('output_slab', 'rectangle', {'x0': gap_hi, 'y0': y_lo, 'x1': size_x, 'y1': y_hi}),
                  GeometrySpec('gap', 'rectangle', {'x0': gap_lo, 'y0': design_lo, 'x1': gap_hi, 'y1': design_hi}),
                  vertical_line('source_line', _SOURCE_X, 0.0, size_y),
                  vertical_line('output_line', _OUTPUT_X, 0.0, size_y)],
        materials=[MaterialSpec('silica', properties={'eps_r': _SILICA_EPS_R}, selection=['all']),
                   MaterialSpec('silicon', properties={'eps_r': _SILICON_EPS_R}, selection=['input_slab',
                                                                                           'output_slab'])],
        physics=[PhysicsSpec(_PHYSICS_NAME, 'em_fdfd_ez', settings={'wavelength': _WAVELENGTH}, features=[
            FeatureSpec('source', 'mode_source', ['source_line'],
                        {'mode_number': 1, 'direction': 'positive', 'power': 1.0, 'phase': 0.0}),
            FeatureSpec(_OBJECTIVE_FEATURE, 'adjoint_objective', ['output_line'],
                        {'quantity': 'mode_power_positive', 'mode_number': 1, 'weight': 1.0}),
            FeatureSpec(_DESIGN_FEATURE, 'design_region', ['gap'],
                        {'eps_min': _SILICA_EPS_R, 'eps_max': _SILICON_EPS_R, 'initial_density': 0.0,
                         'filter_radius': _FILTER_RADIUS, 'projection_beta': 0.0, 'projection_eta': 0.5})])],
        mesh=MeshSpec(mode='uniform', dx=_ADJOINT_CELL),
        study=StudySpec(type=OPTIMIZATION_STUDY, settings={'max_iterations': _MAX_ITERATIONS, 'tolerance': 1e-6,
                                                           'live_update_hz': 0.0}))


def _check_gap(results_by_name):
    """J_final / J_initial of the design_region history vs _REQUIRED_GAIN; measured = the ratio, error = the
    shortfall below it; details: history, monotonicity, design density range."""
    results = results_by_name['gap']
    history = results.result(_PHYSICS_NAME, _DESIGN_FEATURE)
    objectives = np.asarray(history['series']['objective'], dtype=np.float64)
    density = np.asarray(results.field(f'{_PHYSICS_NAME}.design_density').values, dtype=np.float64)
    ratio = float(objectives[-1] / objectives[0]) if objectives[0] > 0.0 else math.nan
    error = max(0.0, _REQUIRED_GAIN - ratio) if math.isfinite(ratio) else math.inf
    details = {'objective_history': objectives.tolist(), 'iterations': int(objectives.size - 1),
               'monotone': bool(np.all(np.diff(objectives) >= -1e-9 * np.abs(objectives[:-1]))),
               'final_grayness': history['final_grayness'], 'mean_density': history['mean_density'],
               'density_range': [float(density.min()), float(density.max())],
               'optimization': results.summary().get('optimization')}
    return {'measured': ratio, 'expected': _REQUIRED_GAIN, 'error': error, 'tolerance': 0.0, 'details': details}


def waveguide_bend_optimization_spec():
    """Template 'waveguide_bend_optimization': em_fdfd_ez 90 degree bend design with beta continuation."""
    design_lo, design_hi = _BEND_DESIGN
    strip_lo, strip_hi = _BEND_STRIP
    return ModelSpec(
        title='Waveguide bend optimization (E_z, 1.55 um)',
        domain=DomainSpec(size_x=_BEND_SIZE, size_y=_BEND_SIZE),
        geometry=[GeometrySpec('input_strip', 'rectangle',
                               {'x0': 0.0, 'y0': strip_lo, 'x1': design_lo, 'y1': strip_hi}),
                  GeometrySpec('output_strip', 'rectangle',
                               {'x0': strip_lo, 'y0': design_hi, 'x1': strip_hi, 'y1': _BEND_SIZE}),
                  GeometrySpec('bend', 'rectangle', {'x0': design_lo, 'y0': design_lo, 'x1': design_hi,
                                                     'y1': design_hi}),
                  vertical_line('source_line', _BEND_SOURCE_X, 0.0, _BEND_SIZE),
                  GeometrySpec('output_line', 'line', {'x0': 0.0, 'y0': _BEND_OUTPUT_Y, 'x1': _BEND_SIZE,
                                                       'y1': _BEND_OUTPUT_Y})],
        materials=[MaterialSpec('silica', library='silica', properties={'eps_r': _SILICA_EPS_R}, selection=['all']),
                   MaterialSpec('silicon', library='silicon', properties={'eps_r': _SILICON_EPS_R},
                                selection=['input_strip', 'output_strip'])],
        physics=[PhysicsSpec(_PHYSICS_NAME, 'em_fdfd_ez', settings={'wavelength': _WAVELENGTH}, features=[
            FeatureSpec('source', 'mode_source', ['source_line'],
                        {'mode_number': 1, 'direction': 'positive', 'power': 1.0, 'phase': 0.0}),
            FeatureSpec(_OBJECTIVE_FEATURE, 'adjoint_objective', ['output_line'],
                        {'quantity': 'mode_power_positive', 'mode_number': 1, 'weight': 1.0}),
            FeatureSpec(_DESIGN_FEATURE, 'design_region', ['bend'],
                        {'eps_min': _SILICA_EPS_R, 'eps_max': _SILICON_EPS_R, 'initial_density': 0.5,
                         'filter_radius': 80e-9, 'projection_beta': 8.0, 'projection_eta': 0.5})])],
        mesh=MeshSpec(mode='uniform', dx=_SLAB_CELL),
        study=StudySpec(type=OPTIMIZATION_STUDY, settings={'max_iterations': 25, 'tolerance': 1e-5,
                                                           'continuation_stages': 3, 'beta_growth': 2.0}))


OPTIMIZATION_SELFTEST_CASES = (
    SelfTestCase(
        name='em_fdfd_design_chain_rule',
        label='Design density filter and projection chain rule',
        description='CPU only: design cells on a disk of a graded 24 x 20 grid (cell widths 16-24 nm), mapped by '
                    'design_density.DesignMap (silica 2.085 to silicon 12.08) with (filter radius 55 nm, projection '
                    'beta 6, eta 0.45) and with no filter or projection. For F = sum(c eps + d eps^2 / 24) with random '
                    'c, d at random densities in [0.1, 0.9] the chain-rule gradient dF/d rho (interpolation, tanh '
                    'projection, transposed area-weighted conic filter) is compared with central differences (step '
                    '1e-6) along 4 random directions; the filter must also keep a constant density (rows sum to 1). '
                    'measured = error = worst relative deviation / 1e-6, expected 0, tolerance 1: float64 round-off '
                    'and the O(step^2) difference error are far below it.',
        specs=lambda: {},
        check=_check_chain_rule),
    SelfTestCase(
        name='em_fdfd_topology_gap',
        label='EM FDFD topology optimisation of a waveguide gap',
        description='The 0.28 um silicon slab of em_fdfd_adjoint_gradient (4 x 2 um all-CPML box, 40 nm mesh, '
                    'em_fdfd_ez at 1.55 um, cpu backend) is cut by a 0.8 um silica gap, which is a design region over '
                    'y 0.72..1.32 um (20 x 15 cells, initial density 0, filter radius 100 nm, no projection). A mode '
                    'source launches mode 1 (1 W/m) toward the gap; the objective is the mode 1 power beyond it '
                    f'(mode_power_positive). An optimization study of at most {_MAX_ITERATIONS} L-BFGS-B iterations '
                    'must raise J by at least the factor 1.5: the diffracting gap passes ~0.2 of the power, a bridged '
                    'gap almost all (on 20 nm cells 1.5 is reached at iteration 4 and 2.38 at 8). '
                    'measured = J_final / J_initial of the design_region history, expected 1.5, error = the '
                    'shortfall below 1.5, tolerance 0. It pins the study loop (density writes, re-solves, adjoint '
                    'gradient through filter and projection, L-BFGS-B bounds), the history result and the '
                    'design_density field.',
        specs=lambda: cpu_specs({'gap': _gap_spec()}),
        check=_check_gap,
        max_wall_time=900.0),
    SelfTestCase(
        name='optimization_eta_gradient',
        label='Design density projection threshold sensitivity',
        description='CPU only: every cell of an 18 x 16 block of a graded grid (16-24 nm cells) mapped by '
                    'design_density.DesignMap (silica to silicon) with (filter 55 nm, beta 6, eta 0.45), (no filter, '
                    'beta 12, eta 0.6) and (filter 40 nm, beta 2, eta 0.3). For F = sum(c eps + d eps^2 / 24) with '
                    'random c, d at random densities in [0.05, 0.95], DesignMap.eta_gradient (dF/d eta through the '
                    'tanh projection, the fabrication sensitivity of the optimization study) is compared with a '
                    'central difference in eta (step 1e-6); without a projection it must be NaN. measured = error = '
                    'worst relative deviation / 1e-6, expected 0, tolerance 1.',
        specs=lambda: {},
        check=_check_eta_gradient),
    SelfTestCase(
        name='em_fdfd_robust_gap',
        label='EM FDFD robust topology optimisation of a waveguide gap',
        description=f'The em_fdfd_topology_gap model (cpu) with a projected design region (beta 4, initial density '
                    f"0.3) and an optimization study robust 'mean' over projection_eta 0.5 -/+ 0.15, at most "
                    f'{_ROBUST_ITERATIONS} L-BFGS-B iterations (three solves per evaluation). Sub-checks: summary '
                    'scenario_objectives holds eroded, dilated and nominal J, all different; objective_final equals '
                    'their mean (relative 1e-12: the last evaluation is the final design); eta_sensitivities holds one '
                    'finite dJ/d eta equal to the design_region result extra; the robust J does not fall over the '
                    'run. It pins the scenario loop (threshold shifts, nominal state last), the combination and the '
                    'summary / result plumbing; the gradient chain itself is pinned by em_fdfd_topology_gap and '
                    'optimization_eta_gradient.',
        specs=lambda: cpu_specs({'robust_gap': _robust_gap_spec()}),
        check=_check_robust_gap,
        max_wall_time=900.0),
)
