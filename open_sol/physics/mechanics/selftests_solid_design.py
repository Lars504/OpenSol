"""Self-tests of the topology optimisation of linear solids (solid_design.py, definition_solid_design.py, model
volume_limit; definition.py, definition3d.py register them): gradients of every objective against central differences,
a uniform bar against closed forms (forces, prescribed displacement, mirror plane, stress), a small stiffest cantilever
under a volume limit, the refusals."""
import copy

import numpy as np

from ...core.constants import AXISYMMETRIC, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import EIGENFREQUENCY_STUDY, OPTIMIZATION_STUDY, STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, float32_value, no_runs
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, ParameterSpec,
                           PhysicsSpec, StudySpec, SweepSpec)

_PHYSICS, _DESIGN, _MATERIAL = 'solid', 'design', 'steel'
_YOUNGS, _DENSITY, _EXPANSION = 200e9, 8000.0, 1e-5
_LENGTH, _HEIGHT, _DEPTH = 2.0, 1.0, 0.5     # [m]; 3D: depth along y, height along z
_STEP = 1e-3                  # density step of the central differences: float32 stiffness rounding ~1e-7 / step
_GRADIENT_TOLERANCE = 3e-4    # relative (that rounding and the curvature over the step)
_EXACT_TOLERANCE = 1e-6       # closed forms the elements hold exactly: float32 material values
_VOID = 1e-6


def _model(three_d, objects, features, *, dx, height=_HEIGHT, poisson=0.3, study=None, order='quadratic', **settings):
    size = {'size_x': _LENGTH, 'size_y': _DEPTH, 'size_z': height} if three_d else {'size_x': _LENGTH, 'size_y': height}
    return ModelSpec(
        title='Self-test: design of a solid', domain=DomainSpec(**size), geometry=objects,
        materials=[MaterialSpec(_MATERIAL, selection=['all'], properties={
            'youngs_modulus': _YOUNGS, 'poisson_ratio': poisson, 'rho': _DENSITY, 'alpha': _EXPANSION})],
        physics=[PhysicsSpec(_PHYSICS, 'solid_mechanics_3d' if three_d else 'solid_mechanics',
                             settings={'discretization': order, **settings}, features=features)],
        meshes=[MeshSpec(name='mesh', kind=TETRAHEDRON_MESH if three_d else TRIANGLE_MESH, mode='uniform', dx=dx,
                         mesher='builtin')],
        solver_defaults=cpu_defaults(),
        study=StudySpec(type=OPTIMIZATION_STUDY, settings={'max_iterations': 1, 'live_update_hz': 0.0,
                                                           'volume_limit': 0.5, **(study or {})}))


def _region(selection=('all',), **params):
    return FeatureSpec(_DESIGN, 'design_region', list(selection), {'void_stiffness': _VOID, **params})


def _goal(name, quantity, **params):
    return FeatureSpec(name, 'adjoint_objective', [], {'quantity': quantity, **params})


# ---- gradients ----
def _rectangle(name, x0, y0, x1, y1):
    return GeometrySpec(name, 'rectangle', {'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1})


def _planar_model():
    """Plane stress with a thickness: a pulled and heated strip with a body force, a spring support and a prescribed
    displacement; the design covers part of it."""
    return _model(False, [
        _rectangle('middle', 0.5, 0.0, 1.5, 1.0), _rectangle('end', 1.5, 0.0, 2.0, 1.0),
        GeometrySpec('tip', 'point', {'x': 1.0, 'y': 0.5}),
        GeometrySpec('edge', 'line', {'x0': 1.5, 'y0': 0.0, 'x1': 1.5, 'y1': 1.0})], [
        FeatureSpec('root', 'fixed', ['x_lo']),
        FeatureSpec('moved', 'displacement', ['x_hi'], {'u_y': 2e-4}),
        FeatureSpec('pull', 'boundary_load', ['x_hi'], {'t_x': 5e7, 't_y': 0.0}),
        FeatureSpec('weight', 'body_force', ['middle'], {'f_x': 1e7, 'f_y': -4e7}),
        FeatureSpec('heat', 'temperature_change', ['all'], {'delta_T': '30 * x'}),
        FeatureSpec('spring', 'spring_support', ['y_lo'], {'k_y': 1e10}),
        _region(['middle'], filter_radius=0.3, projection_beta=2.0, projection_eta=0.45),
        _goal('stiffness', 'compliance'), _goal('tip_motion', 'displacement', component='y', where=['tip']),
        _goal('edge_motion', 'displacement', component='x', where=['edge']),
        _goal('stress', 'von_mises', where=['middle'])],
        dx=0.25, out_of_plane='plane_stress', thickness=0.1)


def _ring_model():
    """Axisymmetric (P1, RAMP): a spinning, accelerated and heated disc, held at the bottom."""
    return _model(False, [_rectangle('middle', 0.5, 0.0, 1.5, 1.0)], [
        FeatureSpec('floor', 'roller', ['y_lo']),
        FeatureSpec('spin', 'centrifugal_load', [], {'omega_z': 100.0}),
        FeatureSpec('push', 'acceleration_load', [], {'a_y': 2e3}),
        FeatureSpec('lift', 'body_force', ['middle'], {'f_x': 0.0, 'f_y': 4e6}),
        FeatureSpec('heat', 'temperature_change', ['all'], {'delta_T': '5 * y'}),
        _region(['middle'], interpolation='ramp', ramp_penalty=4.0, filter_radius=0.3),
        _goal('stiffness', 'compliance'), _goal('growth', 'displacement', component='x', where=['middle']),
        _goal('stress', 'von_mises', exponent=6.0)], dx=0.25, order='linear', geometry=AXISYMMETRIC)


def _block_model(extrude_axis):
    """3D (P2 free elements, P1 columns): a clamped block under traction, weight and heat."""
    free = extrude_axis == 'none'
    objects = [GeometrySpec('middle', 'box', {'x0': 0.5, 'y0': 0.0, 'z0': 0.0, 'x1': 1.5, 'y1': _DEPTH, 'z1': _HEIGHT}),
               GeometrySpec('tip', 'point', {'x': 1.7, 'y': 0.2, 'z': 0.45})]
    return _model(True, objects, [
        FeatureSpec('root', 'fixed', ['x_lo']),
        FeatureSpec('press', 'boundary_load', ['x_hi'], {'t_x': 1e7, 't_y': 0.0, 't_z': -2e7}),
        FeatureSpec('weight', 'body_force', ['middle'], {'f_x': 2e7, 'f_y': 0.0, 'f_z': -4e7}),
        FeatureSpec('push', 'acceleration_load', [], {'a_x': 0.0, 'a_y': 0.0, 'a_z': 3e3}),
        FeatureSpec('heat', 'temperature_change', ['all'], {'delta_T': 20.0}),
        _region(['middle'], extrude_axis=extrude_axis, filter_radius=0.6 if free else 0.4),
        _goal('stiffness', 'compliance'), _goal('tip_motion', 'displacement', component='z', where=['tip']),
        _goal('stress', 'von_mises', where=['middle'])], dx=0.5, order='quadratic' if free else 'linear')


def _solve(solver, region, density):
    region.set_density(density)
    solver.materials_changed(region.array_names)
    solver.solve_design()
    return {objective.name: objective.history[-1] for objective in solver.design_objectives}


def _gradient(solver, region):
    sensitivity = solver.eps_sensitivity()
    return region.density_gradient(sum(region.gather(values) for values in sensitivity.cell_gradients.values()))


def _gradient_checks(checks, label, spec, rng):
    """Adjoint directional derivative of every objective alone (the others at weight 0) and of their mixture against
    central differences from the same solves."""
    from ...model.builder import build
    session = build(spec, log=lambda level, message: None)
    try:
        solver = session.sim.physics[_PHYSICS]
        region, objectives = solver.design_regions[0], solver.design_objectives
        density = rng.uniform(0.25, 0.8, region.n_variables)
        gradients, values = {}, {}
        for chosen in objectives:
            for objective in objectives:
                objective.weight = float(objective is chosen)
            values = _solve(solver, region, density)
            gradients[chosen.name] = _gradient(solver, region)
        for objective in objectives:   # terms of comparable size, both signs
            objective.weight = (-1.0 if objective.quantity == 'compliance' else 1.0) / values[objective.name]
        _solve(solver, region, density)
        mixture = _gradient(solver, region)
        expected = sum(objective.weight * gradients[objective.name] for objective in objectives)
        checks.add_error(f'{label}: one adjoint solve for all', np.linalg.norm(mixture - expected)
                         / np.linalg.norm(expected), 1e-9)
        direction = rng.choice([-1.0, 1.0], region.n_variables) * rng.uniform(0.5, 1.0, region.n_variables)
        above, below = (_solve(solver, region, density + sign * _STEP * direction) for sign in (1.0, -1.0))
        for name, gradient in gradients.items():
            difference = (above[name] - below[name]) / (2.0 * _STEP)
            size = np.linalg.norm(gradient) * np.linalg.norm(direction)   # the derivative along may cancel
            derivative = float(gradient @ direction)
            checks.add_error(f'{label}: {name}', abs(derivative - difference) / max(abs(difference), 0.1 * size),
                             _GRADIENT_TOLERANCE, derivative=derivative, difference=difference)
        _shown_density_checks(checks, label, solver, region, density)
    finally:
        session.close()


def _shown_density_checks(checks, label, solver, region, density):
    """design_density belongs to the shown solution: a restored one shows its own and leaves the design variables; with
    the live one back, the next design shows itself, written before or after the restore."""
    _solve(solver, region, density)
    first, shown = solver.solution_state(materials=True), solver.design_density()
    _solve(solver, region, 1.0 - density)
    live, second = solver.solution_state(materials=True), solver.design_density()
    solver.restore_solution(first)
    checks.add(f'{label}: a restored solution shows its density', np.array_equal(solver.design_density(), shown)
               and not np.array_equal(shown, second) and np.array_equal(region.density, 1.0 - density))
    again = solver.solution_state(materials=True)
    checks.add(f'{label}: and keeps it in a state taken then', np.array_equal(again['design'], shown))
    solver.restore_solution(live)
    back = np.array_equal(solver.design_density(), second)
    region.set_density(density)
    checks.add(f'{label}: the live density follows the design again', back
               and np.array_equal(solver.design_density(), shown))
    solver.restore_solution(live)   # not the density of the regions any more
    _solve(solver, region, density)
    checks.add(f'{label}: a new solve shows its own density', np.array_equal(solver.design_density(), shown))


def _check_gradients(_):
    checks, rng = SubChecks(), np.random.default_rng(11)
    _gradient_checks(checks, 'plane stress', _planar_model(), rng)
    _gradient_checks(checks, 'axisymmetric', _ring_model(), rng)
    return checks.result()


def _check_gradients_3d(_):
    checks, rng = SubChecks(), np.random.default_rng(12)
    _gradient_checks(checks, 'free elements', _block_model('none'), rng)
    _gradient_checks(checks, 'columns', _block_model('z'), rng)
    return checks.result()


# ---- the uniform bar: nu = 0, uniform density, u_x linear: exact elements ----
_TRACTION, _STRETCH, _BAR_DENSITY = 1e7, 1e-4, 0.5


def _bar_model(load, mirrored=False):
    """The bar along x, held at x_lo (rollers), pulled by a traction or by a prescribed displacement at x_hi; mirrored:
    its upper half on a symmetry plane."""
    pull = (FeatureSpec('pull', 'boundary_load', ['x_hi'], {'t_x': _TRACTION, 't_y': 0.0}) if load == 'force' else
            FeatureSpec('pull', 'displacement', ['x_hi'], {'u_x': _STRETCH}))
    return _model(False, [], [
        FeatureSpec('root', 'roller', ['x_lo']),
        FeatureSpec('plane', 'symmetry', ['y_lo']) if mirrored else FeatureSpec('floor', 'roller', ['y_lo']), pull,
        _region(filter_radius=0.3, initial_density=_BAR_DENSITY), _goal('stiffness', 'compliance'),
        _goal('stress', 'von_mises')], dx=0.5, height=0.5 * _HEIGHT if mirrored else _HEIGHT, poisson=0.0,
        order='linear', out_of_plane='plane_stress', thickness=_DEPTH)


def _check_bar(_):
    """C = F^2 L / (s E A) under the force F, C = -s E A u^2 / L under the displacement u; both fall as the bar
    stiffens: dC / d rho = -|C| s' / s. Stress of the filled material: rho^0.5 F / (s A)."""
    from ...model.builder import build
    checks = SubChecks()
    scale = _VOID + (1.0 - _VOID) * _BAR_DENSITY ** 3
    slope = 3.0 * (1.0 - _VOID) * _BAR_DENSITY ** 2 / scale
    area, youngs = _HEIGHT * _DEPTH, float32_value(_YOUNGS * scale)
    pulled = (_TRACTION * area) ** 2 * _LENGTH / (youngs * area)
    moved = -youngs * area * _STRETCH ** 2 / _LENGTH
    for name, load, mirrored, compliance in (('force', 'force', False, pulled),
                                             ('half bar on a symmetry plane', 'force', True, pulled),
                                             ('prescribed displacement', 'displacement', False, moved)):
        session = build(_bar_model(load, mirrored), log=lambda level, message: None)
        try:
            solver = session.sim.physics[_PHYSICS]
            region, (stiffness, stress) = solver.design_regions[0], solver.design_objectives
            stiffness.weight, stress.weight = 1.0, 0.0
            values = _solve(solver, region, np.full(region.n_variables, _BAR_DENSITY))
            checks.add_relative(f'{name}: compliance', values['stiffness'], compliance, _EXACT_TOLERANCE)
            checks.add_relative(f'{name}: slope over a uniform change', float(_gradient(solver, region).sum()),
                                -abs(compliance) * slope, _EXACT_TOLERANCE)
            if load == 'force':
                checks.add_relative(f'{name}: stress of the filled material', values['stress'],
                                    _BAR_DENSITY ** 0.5 * _TRACTION / scale, _EXACT_TOLERANCE)
        finally:
            session.close()
    return checks.result()


# ---- the stiffest cantilever ----
_VOLUME, _ITERATIONS = 0.4, 30
_COMPLIANCE_RATIO = 0.35     # final over initial (uniform) compliance at most
_FULL = 'full'


def _cantilever(full=False):
    """2 : 1 cantilever, clamped at x_lo, loaded on a short line at the middle of x_hi."""
    limit = 1.0 if full else _VOLUME
    return _model(False, [GeometrySpec('pad', 'line', {'x0': _LENGTH, 'y0': 0.4, 'x1': _LENGTH, 'y1': 0.6})], [
        FeatureSpec('root', 'fixed', ['x_lo']),
        FeatureSpec('press', 'segment_load', ['pad'], {'t_x': 0.0, 't_y': -1e6}),
        _region(initial_density=limit, filter_radius=0.12), _goal('stiffness', 'compliance')],
        dx=0.1, out_of_plane='plane_stress', order='linear',
        study={'max_iterations': 1 if full else _ITERATIONS, 'volume_limit': limit})


def _check_cantilever(results_by_name):
    checks = SubChecks()
    summary = results_by_name['design'].summary()['optimization']
    first, last = -summary['objective_initial'], -summary['objective_final']
    full = -results_by_name[_FULL].summary()['optimization']['objective_initial']
    limit = summary['volume_limit']
    checks.add('volume limit reported as met', limit['satisfied'], value=limit['fill_fractions'][0])
    checks.add_error('the limit is used up', abs(limit['fill_fractions'][0] / _VOLUME - 1.0), 0.01)
    checks.add_error('uniform start is SIMP of the full plate',
                     abs(first * (_VOID + (1.0 - _VOID) * _VOLUME ** 3) / full - 1.0), 1e-5)
    checks.add_bound('compliance over the uniform design', last / first, _COMPLIANCE_RATIO)
    checks.add_bound('compliance over the full plate', last / full, 1.0, at_least=True)
    density = np.asarray(results_by_name['design'].field(f'{_PHYSICS}.design_density').values, dtype=np.float64)
    density = density[np.isfinite(density)]
    checks.add('design density shown in [0, 1]', density.size and density.min() >= 0.0 and density.max() <= 1.0 + 1e-6,
               value=float(density.max()))
    return checks.result(iterations=summary['iterations'], evaluations=summary['evaluations'])


# ---- refusals ----
def _rules():
    """{name: (spec, phrase of an expected error; None: no error)}."""
    def changed(edit, base=lambda: _bar_model('force')):
        spec = copy.deepcopy(base())
        edit(spec, spec.physics[0])
        return spec

    def setting(**values):
        return changed(lambda spec, solid: solid.settings.update(values))

    def feature(name, selection=(), **params):
        return changed(lambda spec, solid: solid.features.append(FeatureSpec('extra', name, list(selection), params)))

    def second(spec, solid):
        other = copy.deepcopy(solid)
        other.name = 'second'
        spec.physics.append(other)

    def study(**values):
        return changed(lambda spec, solid: spec.study.settings.update(values))

    return {
        'the bar': (_bar_model('force'), None),
        'the planar gradient model': (_planar_model(), None),
        'the ring': (_ring_model(), None),
        'the block': (_block_model('z'), None),
        'geometric nonlinearity': (setting(geometric_nonlinearity=True),
                                   'geometric_nonlinearity is not in its gradient'),
        'generalized plane strain': (setting(out_of_plane='generalized_plane_strain'), 'generalized_plane_strain'),
        'a feature off the list': (feature('rigid_connector', ['x_hi']), 'rigid_connector is not in the gradient'),
        'two solids': (changed(second), 'takes one solid_mechanics'),
        'a displacement without a place': (feature('adjoint_objective', quantity='displacement'), 'needs a place'),
        'minimum width on triangles': (study(minimum_width=0.5), 'which a triangle mesh has not'),
        'a rectangular mesh': (changed(lambda spec, solid: spec.meshes.__setitem__(
            0, MeshSpec(name='mesh', mode='uniform', dx=0.25))), 'needs a triangle mesh'),
        'another study': (changed(lambda spec, solid: setattr(spec, 'study', StudySpec(type=EIGENFREQUENCY_STUDY))),
                          'studies only'),
    }


def _check_rules(_):
    from ...model.builder import ModelError, build
    from ...model.validate import validate
    checks = SubChecks()
    for name, (spec, phrase) in _rules().items():
        found = [issue.message for issue in validate(spec) if issue.level == 'error']
        checks.add(name, not found if phrase is None else any(phrase in message for message in found), found=found[:3])
    void = _planar_model()
    void.materials[0].selection = ['end']   # nothing under the design

    def build_void():
        build(void, log=lambda level, message: None).close()
    checks.add_raises('a design drawn as void', build_void, ModelError)
    _changing_material_checks(checks)
    _estimate_checks(checks)
    return checks.result()


def _stationary_bar(**properties):
    """The pulled bar of _bar_model with nu 0.3, its left half the design at density 0.5, in a stationary study; the
    material of the right half ('rest') and the design's ('steel') take expressions of the parameters e, nu, a, r."""
    spec = _bar_model('force')
    spec.geometry = [_rectangle('left', 0.0, 0.0, 1.0, _HEIGHT), _rectangle('right', 1.0, 0.0, _LENGTH, _HEIGHT)]
    solid = spec.physics[0]
    solid.features = [feature for feature in solid.features if feature.type not in ('design_region',
                                                                                    'adjoint_objective')]
    solid.features += [_region(['left'], initial_density=_BAR_DENSITY),
                       FeatureSpec('heat', 'temperature_change', ['all'], {'delta_T': 20.0})]
    own = dict(spec.materials[0].properties)
    spec.materials = [MaterialSpec('rest', selection=['right'], properties=dict(own)),
                      MaterialSpec(_MATERIAL, selection=['left'], properties=dict(own))]
    for name, (material, expression) in properties.items():
        spec.materials[0 if material == 'rest' else 1].properties[name] = expression
    spec.parameters = [ParameterSpec('e', _YOUNGS), ParameterSpec('nu', 0.3), ParameterSpec('a', _EXPANSION),
                       ParameterSpec('r', _DENSITY)]
    spec.study = StudySpec(type=STATIONARY_STUDY)
    return spec


def _changing_material_checks(checks):
    """Material values that change after the build under a stationary design (scaled once): E and rho of the design
    make a reuse_build sweep build every value; nu and alpha of the design and E beside it follow the kept build."""
    from ...model.builder import ModelError, build
    from ...model.schema import get_registry
    from ...model.study import _build_takes_every_value

    def quiet(level, message):
        return None

    def displacement(session):
        solver = session.sim.physics[_PHYSICS]
        solver.step(0.0, float('inf'))
        return np.array(solver.system.unknown)

    follows = {'E beside the design': ('youngs_modulus', 'rest', 'e', 2.0 * _YOUNGS),
               'nu of the design': ('poisson_ratio', _MATERIAL, 'nu', 0.1),
               'alpha of the design': ('alpha', _MATERIAL, 'a', 3.0 * _EXPANSION)}
    rebuilt = {'E of the design': ('youngs_modulus', _MATERIAL, 'e', 2.0 * _YOUNGS),
               'rho of the design': ('rho', _MATERIAL, 'r', 2.0 * _DENSITY)}
    for name, (quantity, material, parameter, value) in (follows | rebuilt).items():
        spec, events = _stationary_bar(**{quantity: (material, parameter)}), []
        spec.study.sweep = SweepSpec(parameter, [spec.parameter(parameter).expression, value], reuse_build=True)
        session = build(spec, log=quiet, live_parameters=(parameter,))
        try:
            kept = _build_takes_every_value(session, spec, get_registry(), frozenset({parameter}), events.append)
            texts = [event.message for event in events if event.level == 'warning']
            if name in rebuilt:
                checks.add(f'a sweep of {name} builds every value', not kept and len(texts) == 1
                           and f"material '{_MATERIAL}' {quantity}" in texts[0], texts)
                continue
            before = displacement(session)
            session.set_parameter_values({parameter: value})
            session.reset_run_records()
            after = displacement(session)
        finally:
            session.close()
        spec.study.sweep = None
        spec.parameter(parameter).expression = value
        fresh = build(spec, log=quiet)
        try:
            expected = displacement(fresh)
        finally:
            fresh.close()
        size = np.abs(expected).max()
        checks.add(f'a sweep of {name} keeps the build', kept and not texts, texts)
        checks.add_bound(f'{name}: matters', np.abs(expected - before).max() / size, 1e-2, at_least=True)
        checks.add_error(f'{name}: as built anew', np.abs(after - expected).max() / size, 1e-10)
    heated = {'youngs_modulus': f'{_YOUNGS!r}*(1 - 1e-4*heat_T)', 'rho': f'{_DENSITY!r}*(1 - 1e-4*heat_T)',
              'poisson_ratio': '0.3 + 1e-4*heat_T'}
    for quantity, expression in heated.items():
        for material in (_MATERIAL, 'rest'):
            spec = _stationary_bar(**{quantity: (material, expression)})
            for entry in spec.materials:
                entry.properties['k'] = 1.0
            spec.physics.append(PhysicsSpec('heat', 'heat', features=[
                FeatureSpec('end', 'temperature', ['x_lo'], {})]))
            message = ''
            try:
                build(spec, log=quiet).close()
            except ModelError as error:
                message = str(error)
            refused = material == _MATERIAL and quantity != 'poisson_ratio'
            checks.add(f'{quantity} of the temperature, {"under" if material == _MATERIAL else "beside"} the design',
                       f"material '{_MATERIAL}' has a {quantity} that changes during the run" in message if refused
                       else not message, message)


def _estimate_checks(checks):
    """The run-time recipe counts one factorisation per solved design, and a second solve per design (the adjoint one)
    only with an objective other than the compliance: more iterations cost more, so does that objective."""
    from ...model.schema import get_registry
    from ...model.selftests_time import _synthetic_profile
    from ...model.time_estimate import estimate_time
    registry, profile = get_registry(), _synthetic_profile()

    def seconds(spec, iterations, compliance_only=False):
        spec = copy.deepcopy(spec)
        spec.study.settings['max_iterations'] = iterations
        for feature in spec.physics[0].features:
            if compliance_only and feature.type == 'adjoint_objective':
                feature.enabled = feature.params['quantity'] == 'compliance'
        estimate, message = estimate_time(spec, {}, registry, profile=profile)
        return estimate.seconds_guess if estimate is not None and not estimate.not_estimated else message
    for name, spec in (('2D', _planar_model()), ('3D', _block_model('z'))):
        short, long = seconds(spec, 2), seconds(spec, 20)
        alone = seconds(spec, 20, compliance_only=True)
        priced = all(isinstance(value, float) for value in (short, long, alone))
        checks.add(f'{name}: run time priced per design', priced and long > 2.0 * short and alone < long,
                   value=[short, long, alone])


_GRADIENT_TEXT = ('dJ / d density of the compliance, a mean displacement and the p-norm von Mises stress, through the '
                  'filter, against central differences along one random direction; the mixture of all by one adjoint '
                  'solve is the sum of the single gradients. A restored solution shows its own density. ')
SOLID_DESIGN_CASES_2D = (
    SelfTestCase(name='solid_design_gradient', label='Design of a solid: gradients in 2D',
                 description=f'{_GRADIENT_TEXT}Plane stress (P2, SIMP, projection) with traction, body force, heat, '
                             'springs and a prescribed displacement; axisymmetric (P1, RAMP) with spin, acceleration, '
                             'body force and heat.', specs=no_runs, check=_check_gradients, max_wall_time=60.0),
    SelfTestCase(name='solid_design_bar', label='Design of a solid: uniform bar',
                 description='Compliance and its derivative over a uniform density change of a half-filled bar in '
                             'closed form: under a force C = F^2 L / (s E A), the same from half the bar on a symmetry '
                             'plane; under a prescribed displacement C = -s E A u^2 / L, which also falls as the bar '
                             'stiffens; the p-norm of its uniform stress.', specs=no_runs, check=_check_bar,
                 max_wall_time=60.0),
    SelfTestCase(name='solid_design_cantilever', label='Design of a solid: stiffest cantilever',
                 description='Optimization study: 2 : 1 cantilever at 40 % volume, MMA under the volume limit. The '
                             'design uses the limit up, is far stiffer than the uniform start (whose compliance is '
                             'that of the full plate over the SIMP factor) and softer than the full plate.',
                 specs=lambda: {'design': _cantilever(), _FULL: _cantilever(full=True)}, check=_check_cantilever,
                 max_wall_time=60.0),
    SelfTestCase(name='solid_design_rules', label='Design of a solid: refusals',
                 description='Settings and features off the allow-list, a second solid, a rectangular mesh, a '
                             'displacement objective without a place, minimum widths on triangles, another study, a '
                             'design area drawn as void. In a stationary study a youngs_modulus or rho that a sweep '
                             'changes under the design makes reuse_build build every value and one of the temperature '
                             'is refused, while poisson_ratio, alpha and materials beside the design follow the kept '
                             'build. The run-time estimate grows with the iterations and with an '
                             'objective that needs an adjoint solve.', specs=no_runs, check=_check_rules,
                 max_wall_time=60.0),
)
SOLID_DESIGN_CASES_3D = (
    SelfTestCase(name='solid_design_gradient_3d', label='Design of a solid: gradients in 3D',
                 description=f'{_GRADIENT_TEXT}A block under traction, body force, acceleration and heat: one density '
                             'per element (P2) and one per column (P1).', specs=no_runs, check=_check_gradients_3d,
                 max_wall_time=60.0),
)
