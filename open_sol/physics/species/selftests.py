"""Self-tests of species_transport for what the analytic examples (examples/fluid/species_*.json) do not reach: a
uniform concentration in a pipe flow stays uniform (axisymmetric boxes, flow balance, whole-ring amounts, steady
binding), and a model with every term at once keeps its amounts, has the exact Jacobian and refuses wrong models. All
constants are made up."""
import math

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, no_runs
from ...model.spec import DomainSpec, FeatureSpec, GeometrySpec, MeshSpec, ModelSpec, PhysicsSpec, StudySpec

_SPECIES, _TYPE = 'species', 'species_transport'   # _TYPE = definition.TYPE_NAME (not imported)


def _spec(title, size, cell, settings, features, study, geometry=()):
    return ModelSpec(title=f'Self-test: species ({title})', domain=DomainSpec(size_x=size[0], size_y=size[1]),
                     geometry=list(geometry), physics=[PhysicsSpec(_SPECIES, _TYPE, settings=settings,
                                                                   features=list(features))],
                     meshes=[MeshSpec(name='mesh', kind=TRIANGLE_MESH, mode='uniform', dx=cell, mesher='builtin')],
                     solver_defaults=cpu_defaults(), study=study)


# ---- species_pipe_uniform: water of one concentration through a round pipe ----
_RADIUS, _LENGTH, _PIPE_CELL = 1e-3, 2e-3, 1e-4      # m
_SPEED = 0.02                                         # m/s on the axis
_SITES = 1e-8                                         # mol/m^2 on the pipe wall
_UNIFORM_TOLERANCE = 1e-10
_FLOW_TOLERANCE = 0.01                                # O(h^2): (cell / radius)^2


def _pipe_runs():
    features = [FeatureSpec('salt', 'species', ['all'], {'diffusivity': 1e-9, 'initial_concentration': 2.0}),
                FeatureSpec('flow', 'velocity', ['all'], {'u_x': 0.0, 'u_y': f'{_SPEED}*(1 - (x/{_RADIUS})**2)'}),
                FeatureSpec('inlet', 'concentration', ['y_lo'], {'concentration': 2.0}),
                FeatureSpec('wall', 'surface_binding', ['x_hi'], {'association_rate': 1.0, 'dissociation_rate': 0.5,
                                                                  'site_density': _SITES}),
                FeatureSpec('outlet', 'outflow', ['y_hi'], {})]
    return {'pipe': _spec('pipe', (_RADIUS, _LENGTH), _PIPE_CELL, {'geometry': 'axisymmetric'}, features,
                          StudySpec(type=STATIONARY_STUDY, settings={}))}


def _check_pipe(results_by_name):
    results, checks = results_by_name['pipe'], SubChecks()
    expected = 2.0 * 0.5 * math.pi * _RADIUS ** 2 * _SPEED   # concentration x volume flow of the parabola
    entering, leaving = (float(results.result(_SPECIES, name)['values'][-1]) for name in ('inlet', 'outlet'))
    checks.add_relative('inflow', entering, expected, _FLOW_TOLERANCE)
    checks.add_error('balance', abs(entering + leaving) / expected, _UNIFORM_TOLERANCE)
    occupancy = 2.0 / (2.0 + 0.5)   # c / (c + k_off / k_on), on the wall 2 pi R L
    checks.add_relative('occupancy', results.result(_SPECIES, 'wall')['values'][-1], occupancy, _UNIFORM_TOLERANCE)
    checks.add_relative('bound amount', results.result(_SPECIES, 'wall')['bound_amount'][-1],
                        occupancy * _SITES * 2.0 * math.pi * _RADIUS * _LENGTH, _UNIFORM_TOLERANCE)
    field = np.asarray(results.field('concentration_1', _SPECIES).values, dtype=np.float64)
    checks.add_error('uniform', float(np.nanmax(np.abs(field / 2.0 - 1.0))), 1e-6)   # float32 field
    return checks.result()


# ---- species_all_terms: flow around a block, drift, reactions, sources and surfaces at once ----
_CHANNEL = (2e-3, 1e-3)                               # m
_CHANNEL_CELL = 1e-4
_STEPS, _STEP = 5, 0.05                               # s
_BALANCE_TOLERANCE = 1e-9
_JACOBIAN_TOLERANCE = 1e-6                            # central differences of a smooth residual


def _channel_features():
    return [FeatureSpec('acid', 'species', ['all'], {'species': 1, 'diffusivity': 2e-8, 'charge_number': 1,
                                                     'initial_concentration': '1 + 100*x'}),
            FeatureSpec('base', 'species', ['all'], {'species': 2, 'diffusivity': 1e-8, 'charge_number': -1,
                                                     'initial_concentration': 0.7}),
            FeatureSpec('salt', 'species', ['all'], {'species': 3, 'diffusivity': 3e-8}),
            FeatureSpec('flow', 'velocity', ['all'], {'u_x': '4e-3*y*(1e-3 - y)/1e-6', 'u_y': 0.0}),
            FeatureSpec('field', 'electric_potential', ['all'], {'potential': '0.02*sin(2000*x)*cos(1500*y)'}),
            FeatureSpec('neutralise', 'reaction', ['all'], {'kinetics': 'second_order', 'reactant': 1,
                                                            'second_reactant': 2, 'rate_second': 3.0, 'change_3': 1}),
            FeatureSpec('enzyme', 'reaction', ['patch'], {'kinetics': 'saturating', 'reactant': 3, 'largest_rate': 0.4,
                                                          'half_concentration': 0.1, 'change_2': 2}),
            FeatureSpec('feed', 'source', ['patch'], {'species': 3, 'rate': '0.5*(1 + t)'}),
            FeatureSpec('inlet_acid', 'concentration', ['x_lo'], {'species': 1, 'concentration': '1 + t'}),
            FeatureSpec('inlet_base', 'concentration', ['x_lo'], {'species': 2, 'concentration': 0.7}),
            FeatureSpec('inlet_salt', 'outflow', ['x_lo'], {'species': 3}),
            FeatureSpec('outlet', 'outflow', ['x_hi'], {}),
            FeatureSpec('drip', 'flux', ['y_hi'], {'species': 3, 'inward_flux': 1e-5}),
            FeatureSpec('catalyst', 'surface_reaction', ['y_lo'], {'species': 1, 'product': 3, 'forward_rate': 2e-4,
                                                                   'backward_rate': 5e-5}),
            FeatureSpec('oxidation', 'electrode_flux', ['y_hi'], {'species': 2, 'current_density': '0.5*(1 + t)',
                                                                  'electrons': 2, 'molecules': -1}),
            FeatureSpec('receptor', 'surface_binding', ['y_lo'], {'species': 2, 'association_rate': 2.0,
                                                                  'dissociation_rate': 0.1, 'site_density': 2e-4,
                                                                  'initial_occupancy': 0.3})]


def _channel_spec(features=None, settings=None, study=TIME_DEPENDENT_STUDY):
    timed = {'duration': _STEP * _STEPS} if study == TIME_DEPENDENT_STUDY else {}
    return _spec('all terms', _CHANNEL, _CHANNEL_CELL, {'n_species': 3, 'time_step': _STEP, **(settings or {})},
                 _channel_features() if features is None else features, StudySpec(type=study, settings=timed),
                 geometry=[GeometrySpec('patch', 'rectangle', {'x0': 5e-4, 'y0': 2e-4, 'x1': 1.2e-3, 'y1': 6e-4})])


def _jacobian_error(solver) -> float:
    """Largest difference of the Jacobian along a random direction from central differences, over its largest entry."""
    rng = np.random.default_rng(3)
    direction = np.where(solver.free, rng.uniform(-1.0, 1.0, solver.n_unknowns), 0.0)
    values, step = solver.values.copy(), 1e-5
    solver._refresh_transport()
    exact = solver._jacobian(values, _STEP) @ direction[solver.free]
    ahead, behind = (solver._residual(values + sign * step * direction, values, _STEP)[solver.free]
                     for sign in (1.0, -1.0))
    return float(np.abs((ahead - behind) / (2.0 * step) - exact).max() / np.abs(exact).max())


def _changed(name, **params):
    """The channel features with params of one of them changed (None: the feature is left out)."""
    features = _channel_features()
    return [FeatureSpec(feature.name, feature.type, feature.selection, {**feature.params, **params})
            if feature.name == name else feature for feature in features if feature.name != name or params]


def _check_channel(results_by_name):
    from ...model.builder import build
    from ...model.schema import get_registry
    from ...model.validate import validate
    checks = SubChecks()
    session = build(_channel_spec(), log=lambda level, message: None)
    try:
        solver = session.sim.physics[_SPECIES]
        for index in range(_STEPS):
            solver.step(index * _STEP, _STEP)
        for record in solver.conservation_records():
            checks.add_error(f"balance {record['label']}", record['residual'], _BALANCE_TOLERANCE,
                             terms=record['terms'])
        checks.add_error('jacobian', _jacobian_error(solver), _JACOBIAN_TOLERANCE)
        checks.add('positive', solver.values.min() >= 0.0, value=float(solver.values.min()))
        kept, state = solver.values.copy(), solver.solution_state()
        solver.step(_STEPS * _STEP, _STEP)
        after = solver.values.copy()
        solver.restore_solution(state)
        solver.step(_STEPS * _STEP, _STEP)
        checks.add_error('restored step', float(np.abs(solver.values - after).max() / np.abs(kept).max()), 1e-12)
    finally:
        session.close()
    registry = get_registry()
    sealed = [feature for feature in _channel_features() if feature.type in ('species', 'velocity')]
    wrong = {'species number': _channel_spec(_changed('drip', species=4)),
             'missing species': _channel_spec(_changed('salt')),
             'reactant': _channel_spec(_changed('neutralise', second_reactant=None)),
             'two laws on a face': _channel_spec(_changed('drip', species=1) + [
                 FeatureSpec('cover', 'concentration', ['y_hi'], {'species': 1, 'concentration': 0.0})]),
             'electrode without a current': _channel_spec(_changed('oxidation', current_source='coupled')),
             'closed steady state': _channel_spec(sealed, study=STATIONARY_STUDY)}
    checks.add('valid model', not [issue for issue in validate(_channel_spec(), registry) if issue.level == 'error'])
    for name, spec in wrong.items():
        checks.add(f'refuses {name}', any(issue.level == 'error' for issue in validate(spec, registry)))
    return checks.result()


SPECIES_CASES = (
    SelfTestCase(
        name='species_pipe_uniform', label='Dissolved species: one concentration through a pipe',
        description=('Steady parabolic flow in a round pipe (axisymmetric) with a held concentration at the inlet: the '
                     'concentration is uniform, the inlet carries c x pi R^2 U / 2 (tolerance '
                     f'{_FLOW_TOLERANCE:g}, the mesh) the outlet the same amount and the wall '
                     'binds c / (c + K) of its sites (tolerance '
                     f'{_UNIFORM_TOLERANCE:g}).'),
        specs=_pipe_runs, check=_check_pipe),
    SelfTestCase(
        name='species_all_terms', label='Dissolved species: balance, Jacobian and refusals with every term',
        description=('Three species in a channel with flow, drift, a second-order, a saturating and a surface '
                     'reaction, surface binding, an electrode, sources, fluxes, held and outflow surfaces, a few time '
                     f'steps: change of each amount (dissolved and bound) = inflow + production (tolerance '
                     f'{_BALANCE_TOLERANCE:g}), the Jacobian against central differences (tolerance '
                     f'{_JACOBIAN_TOLERANCE:g}), a step repeated from a stored state, and the errors of six wrong '
                     'models.'),
        specs=no_runs, check=_check_channel),
)
