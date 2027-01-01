"""Self-tests of the design variables of em_fdfd_nonlinear (design.py): chi following the density and poling designs,
their gradients against central differences, and a poling optimisation that must find the quasi-phase-matched grating;
no physics imports."""
import math

import numpy as np

from ...core.constants import C0
from ...model.schema import NONLINEAR_STUDY, OPTIMIZATION_STUDY, SelfTestCase
from ...model.selftest_helpers import (PERIODIC_Y, SubChecks, cell_centre, cpu_defaults, no_runs, relative_error,
                                       single_value, vertical_line)
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)

_PHYSICS = 'nl'
_ROWS = 4
_WAVELENGTH = 1.55e-6               # m
_AMPLITUDE = 1e7                    # V/m


def _strip(name, x0_cell, x1_cell, cell):
    return GeometrySpec(name, 'rectangle', {'x0': x0_cell * cell, 'y0': 0.0, 'x1': x1_cell * cell, 'y1': _ROWS * cell})


def _cell_line(name, index, cell):
    return vertical_line(name, cell_centre(index, cell), 0.0, _ROWS * cell)


# ---- gradients ----
# Strip: y-periodic, 4 rows, CPML along x, uniform 10 nm mesh, eps_r 2.25; pump p (1.55 um) from a line source in cell
# 100, sh = 2 p, a nonlinear slab on cells [200, 265), design cells [205, 245) inside it, objectives on the line in cell
# 365. No model run: each case is built, takes random densities in [0.3, 0.7] in every region, and its dJ/d rho (the
# whole chain: cascade or fixed-point adjoint, dJ/d eps, dJ/d cell_factor, projection, transposed filter) is compared
# along one direction with the central difference of re-solved models. The direction has the sign of the gradient in
# every density (sizes random), so no cancellation hides a wrong density.
_CELL = 10e-9                       # m
_SOURCE_CELL, _OBJECTIVE_CELL, _N_X = 100, 365, 465
_SLAB = (200, 265)
_DESIGN = (205, 245)
_EPS_R = 2.25
_EPS_MAX = 3.0
_STEP = 5e-3                        # density step of the central difference
_GRADIENT_TOLERANCE = 2e-3          # O(step^2) curvature error ~1e-4, float32 factors and eps ~1e-5 (estimates)
_FACTOR_TOLERANCE = 1e-6            # float32 cell factors
_IMBALANCE_TOLERANCE = 1e-9         # power_exchange_imbalance of real chi2
_D = 25e-12                         # m/V
_DEPLETED_D = 10e-9                 # m/V, fictitious: strong back-action over the 0.65 um slab
_N2 = 8.4e-14                       # m^2/W, fictitious: (3/4) chi3 |E|^2 ~ 0.05 at n0^2 = 2.25
_TPA_BETA = 1.4e-7                  # m/W, fictitious: Im chi3 ~ -0.2 Re chi3
_CARRIER_LIFETIME = 1e-10           # s
_EXPONENT = 3.0
_LOSS = {'sigma_e_min': 0.0, 'sigma_e_max': 500.0}   # S/m, fictitious: the loss follows the density
_NEWTON = {'coupling_mode': 'pump_depleted', 'iteration_method': 'newton', 'tolerance': 1e-9, 'max_iterations': 60}
_UNDEPLETED_WEIGHTS = {'sh': 1.0, 'p': 1e-9}
_DEPLETED_WEIGHTS = {'sh': 1.0, 'p': 0.5}
_EZ_CHI2 = {'crystal_class': '3m', 'orientation': 'z_cut'}


def _chi2(name, **params):
    return FeatureSpec(name, 'chi2_medium', ['slab'], params)


def _density_region(**params):
    return FeatureSpec('design', 'design_region', ['design'], {'eps_min': _EPS_R, 'eps_max': _EPS_MAX, **params})


def _poling(**params):
    return FeatureSpec('grating', 'poling_design', ['design'], params)


_GRADIENT_CASES = {   # case -> (channel polarisations, settings, objective weights, features)
    'chi2_undepleted': ({'p': 'hz', 'sh': 'hz'}, {}, _UNDEPLETED_WEIGHTS, (
        _chi2('chi2', crystal_class='general', d22=_D, orientation='z_cut', design_response='solid',
              design_exponent=_EXPONENT),
        _density_region(filter_radius=30e-9, projection_beta=2.0, projection_eta=0.45, **_LOSS))),
    'chi2_depleted_void': ({'p': 'ez', 'sh': 'ez'}, _NEWTON, _DEPLETED_WEIGHTS, (
        _chi2('chi2', **_EZ_CHI2, d33=_DEPLETED_D, design_response='void'),
        _density_region(filter_radius=0.0, **_LOSS))),
    'chi3_carriers': ({'p': 'ez'}, _NEWTON, {'p': 1.0}, (
        FeatureSpec('chi3', 'chi3_medium', ['slab'], {
            'tensor': 'isotropic', 'strength': 'n2_beta', 'n2': _N2, 'tpa_beta': _TPA_BETA, 'free_carriers': True,
            'carrier_lifetime': _CARRIER_LIFETIME, 'design_response': 'solid'}),
        _density_region(filter_radius=0.0))),
    'poling_and_density': ({'p': 'ez', 'sh': 'ez'}, _NEWTON, _DEPLETED_WEIGHTS, (
        _chi2('chi2', **_EZ_CHI2, d33=_DEPLETED_D, design_response='solid'), _density_region(filter_radius=0.0),
        _poling(pattern='periodic', period=260e-9, duty_cycle=0.4, filter_radius=30e-9, projection_beta=2.0))),
    'poling_free': ({'p': 'hz', 'sh': 'hz'}, {}, _UNDEPLETED_WEIGHTS, (
        _chi2('chi2', crystal_class='general', d22=_D, orientation='z_cut'),
        _poling(domain_walls='free', filter_radius=20e-9))),
    # one density per column between two materials with a pole and loss, solved at the peak of J (near 1.66 um)
    'tuned_columns_of_materials': ({'p': 'ez', 'sh': 'ez'}, {}, {'sh': 1.0}, (
        _chi2('chi2', **_EZ_CHI2, d33=_D, design_response='solid'),
        FeatureSpec('design', 'design_region', ['design'], {
            'void_material': 'clear', 'solid_material': 'dense', 'extrude_axis': 'y', 'filter_radius': 30e-9,
            'projection_beta': 2.0}),
        FeatureSpec('pump_intensity', 'intensity_objective', ['design'], {'channel': 'p', 'weight': 1e-4}))),
}
_TUNED_CASE, _TUNED_RANGE = 'tuned_columns_of_materials', 200e-9   # m, half range of the input wavelength
_NAMED_MATERIALS = (   # fictitious: index high enough for a peak of the 0.4 um design inside the range
    MaterialSpec('clear', properties={'eps_r': _EPS_R}),
    MaterialSpec('dense', properties={'eps_r': 30.0, 'sigma_e': 500.0},
                 dispersion=[{'model': 'lorentz', 'delta_eps': 1.0, 'omega_0': 3.2e15, 'gamma': 3e14}]))
_REAL_CHI2_CASES = ('chi2_depleted_void', 'poling_and_density')   # pump-depleted: the W_k must cancel


def _gradient_spec(case):
    polarizations, settings, weights, media = _GRADIENT_CASES[case]
    channels = {'p': {'definition': 'wavelength', 'wavelength': _WAVELENGTH},
                'sh': {'definition': 'combination', 'combination': '2 p'}}
    features = [FeatureSpec(name, 'harmonic_channel', [], {**channels[name], 'polarization': polarization})
                for name, polarization in polarizations.items()]
    features += media
    features.append(FeatureSpec('pump', 'line_source', ['source_line'], {'channel': 'p', 'amplitude': _AMPLITUDE,
                                                                         'phase': 0.0}))
    features += [FeatureSpec(f'{name}_flux', 'adjoint_objective', ['objective_line'],
                             {'channel': name, 'quantity': 'flux', 'weight': weight})
                 for name, weight in weights.items()]
    return ModelSpec(
        title=f'Self-test: em_fdfd_nonlinear design gradient ({case})',
        domain=DomainSpec(size_x=_N_X * _CELL, size_y=_ROWS * _CELL),
        geometry=[_cell_line('source_line', _SOURCE_CELL, _CELL), _cell_line('objective_line', _OBJECTIVE_CELL, _CELL),
                  _strip('slab', *_SLAB, _CELL), _strip('design', *_DESIGN, _CELL)],
        materials=[MaterialSpec('medium', properties={'eps_r': _EPS_R}, selection=['all']),
                   *(_NAMED_MATERIALS if case == _TUNED_CASE else ())],
        physics=[PhysicsSpec(_PHYSICS, 'em_fdfd_nonlinear', settings={**PERIODIC_Y, **settings}, features=features)],
        mesh=MeshSpec(mode='uniform', dx=_CELL),
        solver_defaults=cpu_defaults(),
        study=StudySpec(type=OPTIMIZATION_STUDY))


def _expected_factor(case, density):
    """cell_factor of the medium at the projected densities (box array, NaN off the design), None: not a closed form of
    the density alone."""
    inside = ~np.isnan(density)
    if case == 'chi2_undepleted':
        return np.where(inside, density ** _EXPONENT, 1.0)
    if case == 'chi2_depleted_void':
        return np.where(inside, 1.0 - density, 1.0)
    if case == 'chi3_carriers':   # n0^2 of the material that carries chi: eps_max on the design cells
        return np.where(inside, _EPS_MAX * density, _EPS_R)
    return None


def _check_case(case, seed, checks):
    """Adds the sub-checks of one model to `checks`; returns its details."""
    from ...model.builder import build
    from ..em.adjoint import objective_cotangents
    session = build(_gradient_spec(case), log=lambda level, message: None)
    try:
        solver = session.sim.physics[_PHYSICS]
        regions = solver.design_regions
        arrays = tuple(sorted({name for region in regions for name in region.array_names}))
        parts = np.cumsum([0] + [region.n_variables for region in regions])
        converged, peaks = [], [None]

        def solve(densities):
            for region, start, stop in zip(regions, parts[:-1], parts[1:]):
                region.set_density(densities[start:stop])
            solver.materials_changed(arrays)
            if case == _TUNED_CASE:   # dJ/d omega = 0 there: the plain gradient is that of the peak value
                peak = solver.solve_at_resonance(solver.retune_window(_TUNED_RANGE), peaks[-1])   # follows the first
                converged.append(peak.converged and not peak.at_edge and peak.jumped_from is None)
                peaks.append(peak)
            else:
                solver.solve_design()
            converged.append(solver.cascade.converged)

        def objective(densities):
            solve(densities)
            return sum(objective_cotangents(physics)[0] for physics in solver.channel_physics)

        rng = np.random.default_rng(seed)
        densities = rng.uniform(0.3, 0.7, parts[-1])
        value = objective(densities)
        sensitivity = solver.eps_sensitivity()
        gradients = []
        for region in regions:   # as the optimization study chains them
            gradients.append(region.density_gradient(region.gather_gradient(sensitivity.cell_gradients)))
        gradient = np.concatenate(gradients)
        scalars = solver.scalars()
        medium = solver.media[0]
        painted = np.asarray(solver.design_density()[medium.box], dtype=np.float64)
        expected = _expected_factor(case, np.where(painted > 0.0, painted, np.nan))
        if expected is not None:
            deviation = float(np.max(np.abs(np.asarray(medium.cell_factor, dtype=np.float64) / expected - 1.0)))
            checks.add_error(f'{case} cell factor', deviation, _FACTOR_TOLERANCE)
        if case in _REAL_CHI2_CASES:
            checks.add_error(f'{case} power exchange', scalars['power_exchange_imbalance'], _IMBALANCE_TOLERANCE)
        ratios = {}
        for region, start, stop in zip(regions, parts[:-1], parts[1:]):   # one direction per region
            direction = np.zeros(parts[-1])
            direction[start:stop] = (np.where(gradient[start:stop] < 0.0, -1.0, 1.0)
                                     * rng.uniform(0.2, 1.0, stop - start))
            difference = (objective(densities + _STEP * direction) - objective(densities - _STEP * direction)) / (
                2.0 * _STEP)
            ratios[type(region).__name__] = float(gradient @ direction) / difference if difference else math.nan
        checks.add_error(f'{case} gradient', max(abs(ratio - 1.0) for ratio in ratios.values()), _GRADIENT_TOLERANCE,
                         ratios=ratios)
        checks.add(f'{case} converged', all(converged))
        checks.add_error(f'{case} objective', relative_error(sensitivity.objective, value), 1e-12)
        return {'objective': value, 'densities': int(parts[-1])}
    finally:
        session.close()


def _check_gradients(_results_by_name):
    """error = failed sub-checks (tolerance 0)."""
    checks = SubChecks()
    details = {case: _check_case(case, seed, checks) for seed, case in enumerate(_GRADIENT_CASES)}
    return checks.result(models=details)


# ---- the quasi-phase-matched grating ----
# One Lorentz medium fills the strip (no reflection), its eps_inf and strength chosen on the lattice of the 5-point
# operator (one-dimensional here): K = 2 asin(k0 h sqrt(eps) / 2) per cell, dK = K_2w - 2 K_w = pi / M, so a domain of
# quasi-phase matching is M cells exactly. The SH behind a slab of N M cells is |sum_j d_j exp(j dK j)|: every domain of
# M cells adds 1 / sin(dK / 2) in phase when the sign flips at each coherence length, and a uniform slab of odd N keeps
# the last one alone, so the SH power ratio is N^2 whatever the losses of the absorbing layers. The best grating is
# also the best +-1 pattern of all (d_j = sign(cos(dK j + phi)); its value depends on phi by 0.14 % only, so its walls
# are M cells apart but may sit anywhere; from a uniform start the gradient puts them at multiples of M). P is linear
# in d: J(0.1) = 0.01 J(1).
_QPM_CELL = 20e-9                   # m
_DOMAIN_CELLS = 30                  # M: coherence length 0.6 um
_N_DOMAINS = 5                      # N, odd
_QPM_SOURCE, _QPM_START = 50, 100
_QPM_STOP = _QPM_START + _N_DOMAINS * _DOMAIN_CELLS
_QPM_OBJECTIVE, _QPM_N_X = _QPM_STOP + 50, _QPM_STOP + 100
_PUMP_EPS = 2.25
_RESONANCE_WAVELENGTH = 0.7e-6      # m
_START_SCALE = 0.1
_QPM_ITERATIONS = 10
_POWER_TOLERANCE = 0.02             # strips next to a wall add ~cos(dK / 2) of their share: a few unfinished ones
_START_TOLERANCE = 1e-5             # float32 factor 0.1
_WALL_TOLERANCE_CELLS = 1.5


def _lorentz_medium():
    """(eps_inf, delta_eps) with eps(pump) = _PUMP_EPS and the lattice mismatch pi / M."""
    pump_phase = 2.0 * math.pi * _QPM_CELL / _WAVELENGTH   # k0 h
    pump = 2.0 * math.asin(0.5 * pump_phase * math.sqrt(_PUMP_EPS))
    harmonic = 2.0 * pump + math.pi / _DOMAIN_CELLS
    harmonic_eps = (math.sin(0.5 * harmonic) / pump_phase) ** 2
    pump_response, harmonic_response = (1.0 / (1.0 - (_RESONANCE_WAVELENGTH * order / _WAVELENGTH) ** 2)
                                        for order in (1, 2))
    delta_eps = (harmonic_eps - _PUMP_EPS) / (harmonic_response - pump_response)
    return _PUMP_EPS - delta_eps * pump_response, delta_eps


def _qpm_spec(design):
    """The uniformly poled slab (nonlinear study), or its poling design (optimization study)."""
    eps_inf, delta_eps = _lorentz_medium()
    lorentz = {'model': 'lorentz', 'delta_eps': delta_eps, 'gamma': 0.0,
               'omega_0': 2.0 * math.pi * C0 / _RESONANCE_WAVELENGTH}
    features = [
        FeatureSpec('p', 'harmonic_channel', [], {'definition': 'wavelength', 'wavelength': _WAVELENGTH,
                                                  'polarization': 'ez'}),
        FeatureSpec('sh', 'harmonic_channel', [], {'definition': 'combination', 'combination': '2 p',
                                                   'polarization': 'ez'}),
        _chi2('chi2', **_EZ_CHI2, d33=_D),
        FeatureSpec('pump', 'line_source', ['source_line'], {'channel': 'p', 'amplitude': _AMPLITUDE, 'phase': 0.0}),
        FeatureSpec('sh_flux', 'adjoint_objective', ['objective_line'], {'channel': 'sh', 'quantity': 'flux',
                                                                         'weight': 1.0})]
    study = StudySpec(type=NONLINEAR_STUDY)
    if design:
        features.append(FeatureSpec('grating', 'poling_design', ['slab'], {
            'initial_scale': _START_SCALE, 'filter_radius': 0.0, 'projection_beta': 0.0}))
        study = StudySpec(type=OPTIMIZATION_STUDY, settings={'max_iterations': _QPM_ITERATIONS, 'tolerance': 0.0,
                                                             'live_update_hz': 0.0})
    return ModelSpec(
        title=f"Self-test: em_fdfd_nonlinear poling {'optimisation' if design else 'reference'}",
        domain=DomainSpec(size_x=_QPM_N_X * _QPM_CELL, size_y=_ROWS * _QPM_CELL),
        geometry=[_cell_line('source_line', _QPM_SOURCE, _QPM_CELL),
                  _cell_line('objective_line', _QPM_OBJECTIVE, _QPM_CELL),
                  _strip('slab', _QPM_START, _QPM_STOP, _QPM_CELL)],
        materials=[MaterialSpec('medium', properties={'eps_r': eps_inf}, dispersion=[lorentz], selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, 'em_fdfd_nonlinear', settings=dict(PERIODIC_Y), features=features)],
        mesh=MeshSpec(mode='uniform', dx=_QPM_CELL),
        solver_defaults=cpu_defaults(),
        study=study)


def _check_qpm(results_by_name):
    """SH power of the optimised grating against N^2 x the uniform slab, its start against 0.01 x it, its walls and the
    stored poling field; error = failed sub-checks (tolerance 0)."""
    uniform = single_value(results_by_name['uniform'].result(_PHYSICS, 'sh_flux')['series']['value'], 'sh_flux')
    results = results_by_name['design']
    record = results.summary().get('optimization') or {}
    poling = results.result(_PHYSICS, 'grating')
    walls = np.asarray(poling['domain_walls'], dtype=np.float64) / _QPM_CELL - _QPM_START
    field = np.asarray(results.field(f'{_PHYSICS}.poling').values, dtype=np.float64)
    checks = SubChecks()
    checks.add_relative('start J / uniform J', record.get('objective_initial', math.nan) / uniform, _START_SCALE ** 2,
                        _START_TOLERANCE)
    checks.add_relative('final J / uniform J', record.get('objective_final', math.nan) / uniform,
                        float(_N_DOMAINS ** 2), _POWER_TOLERANCE, iterations=record.get('iterations'))
    checks.add('number of walls', walls.size == _N_DOMAINS - 1, int(walls.size))
    if walls.size == _N_DOMAINS - 1:
        misplaced = np.max(np.abs(walls - _DOMAIN_CELLS * np.arange(1, _N_DOMAINS)))
        checks.add_error('wall positions [cells]', misplaced, _WALL_TOLERANCE_CELLS)
    checks.add('poling field in [-1, 1], both signs', bool(np.nanmin(field) < -0.9 and np.nanmax(field) > 0.9
                                                           and np.nanmax(np.abs(field)) <= 1.0 + 1e-6))
    return checks.result(walls_cells=walls.tolist(), uniform_objective=uniform, optimization=record)


DESIGN_SELFTESTS = (
    SelfTestCase(
        name='nlfd_design_media_gradient',
        label='NLFD: chi following the density and poling designs, gradient vs finite difference',
        description='CPU, no model run: six y-periodic strips (4 rows, uniform 10 nm mesh, eps_r 2.25, pump 1.55 um '
                    f'at {_AMPLITUDE:g} V/m, a 65-cell nonlinear slab, 40 design columns inside it, flux objectives '
                    'behind it) are built and solved at random densities in [0.3, 0.7]. chi2_undepleted: hz SHG, '
                    f'design_response solid with exponent {_EXPONENT:g}, filter and projection; chi2_depleted_void: ez '
                    f'SHG with a fictitious d33 = {_DEPLETED_D:g} m/V, pump_depleted newton, design_response void; '
                    'chi3_carriers: SPM with n2 / tpa_beta at the per-cell n0 and free carriers, newton, solid; '
                    'poling_and_density: a strip poling_design (filter, projection) and a design_region on the same '
                    'cells, newton; poling_free: one density per cell, hz, undepleted; tuned_columns_of_materials: '
                    'extrude_axis y between two named materials (pole and sigma_e), an intensity_objective of the '
                    'pump, every solve at the peak of J within '
                    f'{_TUNED_RANGE * 1e9:g} nm (retune resonance). Per region the adjoint '
                    'directional derivative (dJ/d eps and dJ/d cell_factor through projection and transposed filter) '
                    'along a direction with the sign of the gradient in every density must equal the central '
                    f'difference of re-solved models (step {_STEP:g}) within {_GRADIENT_TOLERANCE:g}. Also: '
                    'the cell factors equal rho_bar^p, 1 - rho_bar and eps_max rho_bar (n0^2 of the material that '
                    f'carries chi) within {_FACTOR_TOLERANCE:g}, power_exchange_imbalance of the real chi2 stays below '
                    f'{_IMBALANCE_TOLERANCE:g}, every solve converged and eps_sensitivity J = the objectives. '
                    'error = failed sub-checks, tolerance 0.',
        specs=no_runs,
        check=_check_gradients),
    SelfTestCase(
        name='nlfd_poling_optimization',
        label='NLFD: poling optimisation finds the quasi-phase-matched grating',
        description=f'CPU: a strip (4 rows, 20 nm mesh, ez, undepleted) filled with one lossless Lorentz medium whose '
                    f'lattice coherence length is exactly {_DOMAIN_CELLS} cells; a chi2 slab of {_N_DOMAINS} coherence '
                    f'lengths. Run 1: uniform poling. Run 2: poling_design (strips, no filter, no projection) from the '
                    f'uniform d = {_START_SCALE:g}, at most {_QPM_ITERATIONS} L-BFGS-B iterations on the SH flux. '
                    f'Known optimum: the sign flips at each coherence length and the SH power is {_N_DOMAINS}^2 times '
                    'that of the uniform slab (exact lattice sum: a uniform slab of an odd number of coherence lengths '
                    f'keeps one of them). Sub-checks: final J / uniform J = {_N_DOMAINS ** 2} within '
                    f'{_POWER_TOLERANCE:g}, start J / uniform J = {_START_SCALE:g}^2 within {_START_TOLERANCE:g}, '
                    f'{_N_DOMAINS - 1} domain walls within {_WALL_TOLERANCE_CELLS:g} cells of the multiples of the '
                    'coherence length, the stored poling field. error = failed sub-checks, tolerance 0.',
        specs=lambda: {'uniform': _qpm_spec(False), 'design': _qpm_spec(True)},
        check=_check_qpm),
)
