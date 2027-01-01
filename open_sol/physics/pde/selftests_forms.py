"""general_form_pde / weak_form_pde self-tests: the derivative rules of model.expression_derivatives against central
differences and the refusals of malformed forms (no runs), weak-form Poisson / Helmholtz, one nonlinear problem
written in coefficient, general and weak form (all three exact and equal), weak-form heat (BDF2) and utt eigenvalues,
weak constraints with Lagrange multipliers, and the general form on tetrahedra. Also the 'pde_weak_poisson_square'
template. Registered by definition_forms.register."""
import math

from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import (EIGENFREQUENCY_STUDY, STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase,
                             SelfTestVariant)
from ...model.selftest_helpers import SubChecks, cpu_defaults, last_value, no_runs, scaled_worst_result
from ...model.spec import DomainSpec, FeatureSpec, GeometrySpec, MeshSpec, ModelSpec, PhysicsSpec, StudySpec
from .selftests import CUBE_FACES, CUBE_POINT, OFF_CENTRE, PROBE, SIN_SIN, SQUARE_FACES, square_eigenvalues

GENERAL_TYPE = 'general_form_pde'   # = definition_forms.GENERAL_TYPE_NAME (definition_forms imports this module)
WEAK_TYPE = 'weak_form_pde'         # = definition_forms.WEAK_TYPE_NAME
COEFFICIENT_TYPE = 'coefficient_form_pde'
LAPLACE = '-dot(grad(u), grad(test(u)))'
_GPU_VARIANT = SelfTestVariant('gpu', 1.0, backend='gpu')


def _square_spec(title, type_name, features, settings=None, element=0.125, study=None, n_variables=1):
    """Unit square, triangles of size `element`, one physics 'pde' of type_name, probe points 'centre' and
    'off_centre'."""
    points = [GeometrySpec('centre', 'point', {'x': PROBE[0], 'y': PROBE[1]}),
              GeometrySpec('off_centre', 'point', {'x': OFF_CENTRE[0], 'y': OFF_CENTRE[1]})]
    return ModelSpec(
        title=title, domain=DomainSpec(size_x=1.0, size_y=1.0), geometry=points,
        physics=[PhysicsSpec('pde', type_name, settings={'n_variables': n_variables, **(settings or {})},
                             features=features)],
        meshes=[MeshSpec(name='mesh', kind=TRIANGLE_MESH, mode='uniform', dx=element)],
        solver_defaults=cpu_defaults(), study=study or StudySpec(type=STATIONARY_STUDY))


def _probes():
    return [FeatureSpec('centre_u', 'pde_probe', ['centre'], {'variable': 'u'}),
            FeatureSpec('off_u', 'pde_probe', ['off_centre'], {'variable': 'u'})]


def _weak(text, name='equation'):
    return FeatureSpec(name, 'weak_contribution', ['all'], {'weak': text})


def _walls(value='0', faces=None, name='walls'):
    return FeatureSpec(name, 'dirichlet', faces or SQUARE_FACES, {'equation': 1, 'value': value})


def _start(value):
    return FeatureSpec('start', 'initial_values', ['all'], {'equation': 1, 'value': value, 'rate': '0'})


# ---- derivative rules (no runs) ----
DERIVATIVE_TOLERANCE = 1e-6   # |exact - central difference| / max(|central difference|, 1)
# arguments in [0.3, 0.9] away from every kink of the cases (1/3, 0.5, 0.6, 2/3, 0.75)
DERIVATIVE_POINTS = (0.31, 0.37, 0.43, 0.47, 0.53, 0.58, 0.63, 0.71, 0.79, 0.87)
DERIVATIVE_CASES = (
    'sin(2*u)', 'cos(u)*u', 'tan(u)', 'asin(u)', 'acos(u)', 'atan(3*u)', 'atan2(u, 0.7)', 'atan2(0.4, u)',
    'sinh(u)', 'cosh(u)', 'tanh(u)', 'exp(-u**2)', 'log(u)', 'log10(u)', 'sqrt(u)', 'abs(u - 0.5)',
    'min(u, 0.6, 2*u)', 'max(u, 0.6)', 'where(u > 0.5, u**2, -u)', 'floor(3*u)*u', 'ceil(u)', 'sign(u - 0.5)*u',
    'pow(u, 2.5)', 'u**u', '2**u', 'u**-1.5', 'u % 0.25', 'u // 0.25', 'hypot(u, 0.3)', 'j0(u)', 'j1(u)', 'y0(u)',
    'y1(u)', 'i0(u)', 'i1(u)', 'k0(u)', 'k1(u)', 'erf(u)', 'erfc(u)', '1/(1 + u**2)', '(u - 1)/(u + 2)',
    '-u**3 + 4*u', 'u*sin(u)/exp(u)', 'hopping_factor(u, 300 + 20*u, 0.1, 3, 0.2, 310)',
    'exponential_factor(u, 2*u, 0.5, 0.3, 0.1, 0.2)', 'field_grading_factor(u, 0.4, 3, 0.8)',
    'interpolate(u**2, 0.1, 1, 0.5, 3, 1.3, -2)')
# (name, expected message fragment, call kind, arguments): malformed forms and refusals
_MALFORMED = (
    ('two_tests', 'multiplies two test functions', 'weak', 'u*test(u)*test(u)'),
    ('term_without_test', 'has no test function', 'weak', 'ux*test(ux) + 1'),
    ('no_test_at_all', 'has no test function', 'weak', 'u*ux'),
    ('vector_outside_dot', 'is a vector', 'weak', 'grad(u)*test(u)'),
    ('test_of_expression', 'test() takes', 'weak', 'test(u**2)'),
    ('function_of_test', 'not linear in the test', 'weak', 'sin(test(u))'),
    ('test_in_condition', 'condition of where()', 'weak', 'where(test(u), u, 1)*test(u)'),
    ('divide_by_test', 'divides by a test function', 'weak', 'u/test(u)'),
    ('complex_value', 'complex values', 'weak', '1j*u*test(u)'),
    ('reserved_name', 'reserved', 'weak', 'test__u*u'),
    ('dot_of_scalars', 'two vectors', 'weak', 'dot(grad(u), test(u))'),
    ('boundary_gradient', 'not available on boundaries', 'boundary', 'ux*test(u)'),
    ('constraint_gradient', 'not available on boundaries', 'constraint', 'ux - 1'),
    ('constraint_without_variable', 'reads no dependent variable', 'constraint', 'x - 1'),
    ('constraint_own_multiplier', 'own multiplier', 'constraint', 'v - u'),
    ('constraint_rate', 'time derivatives', 'constraint', 'ut'),
    ('general_flux_z_2d', 'needs a 3D model', 'general', 'uz'),
    ('general_empty', 'has no term', 'general', ''),
    ('complex_derivative', 'cannot differentiate', 'derivative', 're(u)'),
    ('bessel_order_derivative', 'cannot differentiate', 'derivative', 'besselj(0, u)'),
)


def _malformed_call(kind, text):
    from .forms import compile_constraint, compile_general, compile_weak
    from ...model.expression_derivatives import differentiate
    from ...model.expressions import parse_expression
    if kind == 'weak':
        return lambda: compile_weak(text, 2, 2)
    if kind == 'boundary':
        return lambda: compile_weak(text, 2, 2, True)
    if kind == 'constraint':
        return lambda: compile_constraint(text, 1, 2, 2)
    if kind == 'general':
        return lambda: compile_general({'flux_z': text} if text else {}, 0, 2, 2)
    return lambda: differentiate(parse_expression(text), 'u')


def _check_derivatives(results):
    import ast

    import numpy as np

    from ...model.expression_derivatives import DERIVATIVE_RULES, NOT_DIFFERENTIABLE, differentiate
    from ...model.expressions import (FUNCTION_NAMES, ExpressionError, compile_expression, expression_from_tree,
                                      parse_expression)
    from .forms import compile_weak
    checks = SubChecks()
    u = np.array(DERIVATIVE_POINTS, dtype=np.float64)
    step = 1e-5
    called = set()
    for text in DERIVATIVE_CASES:
        tree = parse_expression(text)
        called |= {node.func.id for node in ast.walk(tree) if isinstance(node, ast.Call)}
        function = compile_expression(text)
        exact = np.broadcast_to(np.asarray(expression_from_tree(differentiate(tree, 'u')).evaluate({'u': u}),
                                           dtype=np.float64), u.shape)
        central = (np.asarray(function.evaluate({'u': u + step}), dtype=np.float64)
                   - np.asarray(function.evaluate({'u': u - step}), dtype=np.float64)) / (2.0 * step)
        error = float(np.max(np.abs(exact - central)) / max(float(np.max(np.abs(central))), 1.0))
        checks.add_error(f'd/du {text}', error, DERIVATIVE_TOLERANCE)
    covered = (DERIVATIVE_RULES | NOT_DIFFERENTIABLE) >= FUNCTION_NAMES
    checks.add('every_function_has_a_rule_or_a_refusal', covered,
               missing=sorted(FUNCTION_NAMES - DERIVATIVE_RULES - NOT_DIFFERENTIABLE))
    checks.add('every_rule_is_tested', DERIVATIVE_RULES <= called, untested=sorted(DERIVATIVE_RULES - called))
    for name, fragment, kind, text in _MALFORMED:
        try:
            _malformed_call(kind, text)()
        except ExpressionError as error:
            checks.add(f'refuses_{name}', fragment in str(error), message=str(error), expected_fragment=fragment)
        else:
            checks.add(f'refuses_{name}', False, message='nothing raised', expected_fragment=fragment)
    # structure of a linear Laplace form: two flux terms, two constant gradient derivatives, nothing nonlinear
    terms = compile_weak(f'{LAPLACE} - 4*test(u)', 1, 2)
    checks.add('laplace_structure', set(terms.flux) == {(0, 0), (0, 1)} and set(terms.source) == {0}
               and set(terms.derivatives) == {(0, 0, 0, 0, 'value'), (0, 1, 0, 1, 'value')}
               and not terms.jacobian_names, flux=sorted(map(str, terms.flux)),
               derivatives=sorted(map(str, terms.derivatives)))
    return checks.result()


# ---- weak Poisson and Helmholtz on the unit square ----
WEAK_TOLERANCES = {'poisson': 1e-6, 'helmholtz': 5e-3}


def _weak_runs():
    poisson = [_weak(f'{LAPLACE} - 4*test(u)'), _walls('x**2 + y**2'), *_probes()]
    helmholtz = [_weak(f'{LAPLACE} + 10*u*test(u) + (2*pi**2 - 10)*{SIN_SIN}*test(u)'), _walls('0'), *_probes()]
    return {'poisson': _square_spec('Self-test: weak form Poisson, quadratic (P2 exact)', WEAK_TYPE, poisson),
            'helmholtz': _square_spec('Self-test: weak form Helmholtz, sin sin', WEAK_TYPE, helmholtz)}


def _check_weak(results):
    errors = {}
    for x, y, feature in ((*PROBE, 'centre_u'), (*OFF_CENTRE, 'off_u')):
        errors[f'poisson.{feature}'] = abs(last_value(results['poisson'], 'pde', feature) - (x * x + y * y))
        if 'helmholtz' in results:   # the gpu variant repeats poisson only
            errors[f'helmholtz.{feature}'] = abs(last_value(results['helmholtz'], 'pde', feature)
                                                 - math.sin(math.pi * x) * math.sin(math.pi * y))
    return scaled_worst_result(errors, {name: WEAK_TOLERANCES[name.split('.')[0]] for name in errors})


# ---- one nonlinear problem in three forms: -div((1 + |grad u|^2) grad u) = -2 - 24 x^2, u = x^2 ----
AGREE_TOLERANCE = 1e-6
AGREE_MAX_NEWTON = 10
NONLINEAR_SOURCE = '-2 - 24*x**2'
NONLINEAR_C = '1 + ux**2 + uy**2'


def nonlinear_weak_text(c=NONLINEAR_C, source=NONLINEAR_SOURCE) -> str:
    """Weak form of -div(c grad u) = source."""
    return f'-({c})*dot(grad(u), grad(test(u))) + ({source})*test(u)'


def _agree_runs():
    # start at the linear interpolant of the wall values: from u = 0 the jump at x_hi (|grad u| = 1 / h in the last
    # elements) holds Newton in its cubic phase (residual / 3.4 per step) for 9 of 13 iterations
    sides = [_walls('0', ['x_lo'], 'left'), _walls('1', ['x_hi'], 'right'), _start('x'), *_probes()]
    settings = {'max_iterations': 30, 'tolerance': 1e-10}
    coefficient = [FeatureSpec('coefficients_1', 'coefficients', ['all'],
                               {'equation': 1, 'c': NONLINEAR_C, 'f': NONLINEAR_SOURCE}), *sides]
    general = [FeatureSpec('equation', 'general_form', ['all'],
                           {'equation': 1, 'flux_x': f'-({NONLINEAR_C})*ux', 'flux_y': f'-({NONLINEAR_C})*uy',
                            'source': NONLINEAR_SOURCE}), *sides]
    weak = [_weak(nonlinear_weak_text()), *sides]
    return {'coefficient': _square_spec('Self-test: nonlinear diffusion, coefficient form', COEFFICIENT_TYPE,
                                        coefficient, settings),
            'general': _square_spec('Self-test: nonlinear diffusion, general form', GENERAL_TYPE, general, settings),
            'weak': _square_spec('Self-test: nonlinear diffusion, weak form', WEAK_TYPE, weak, settings)}


def _check_agree(results):
    errors, tolerances, iterations = {}, {}, {}
    for run in ('coefficient', 'general', 'weak'):
        for x, feature in ((PROBE[0], 'centre_u'), (OFF_CENTRE[0], 'off_u')):
            errors[f'{run}.{feature}'] = abs(last_value(results[run], 'pde', feature) - x * x)
    for first, second in (('coefficient', 'general'), ('coefficient', 'weak'), ('general', 'weak')):
        for feature in ('centre_u', 'off_u'):
            errors[f'{first}_vs_{second}.{feature}'] = abs(last_value(results[first], 'pde', feature)
                                                           - last_value(results[second], 'pde', feature))
    for name in errors:
        tolerances[name] = AGREE_TOLERANCE
    for run in ('general', 'weak'):
        record = (results[run].summary().get('solvers') or {}).get('pde') or {}
        count = (record.get('counters') or {}).get('newton_iterations', math.nan)
        iterations[run] = count
        errors[f'{run}.newton_iterations'] = float(count)
        tolerances[f'{run}.newton_iterations'] = float(AGREE_MAX_NEWTON)
    return scaled_worst_result(errors, tolerances, newton_iterations=iterations)


# ---- weak heat (BDF2) against the exact mode and the coefficient form; utt eigenvalues ----
HEAT_DT, HEAT_DURATION = 1e-3, 0.05
HEAT_TOLERANCE, HEAT_AGREEMENT = 2e-3, 1e-6
EIGEN_COUNT, EIGEN_TOLERANCE = 6, 1e-3


def _heat_eigen_runs():
    transient = {'time_mode': 'transient', 'time_scheme': 'bdf2', 'time_step': HEAT_DT}
    study = StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': HEAT_DURATION, 'n_snapshots': 1})
    weak = [_weak(f'{LAPLACE} - ut*test(u)'), _walls('0'), _start(SIN_SIN), *_probes()]
    coefficient = [FeatureSpec('coefficients_1', 'coefficients', ['all'], {'equation': 1, 'c': '1', 'd_a': '1'}),
                   _walls('0'), _start(SIN_SIN), *_probes()]
    eigen = [_weak(f'{LAPLACE} - utt*test(u)'), _walls('0'), FeatureSpec('eigenvalues', 'eigenvalue_table', [], {})]
    return {
        'heat_weak': _square_spec('Self-test: weak form heat equation, BDF2', WEAK_TYPE, weak, transient,
                                  study=study),
        'heat_coefficient': _square_spec('Self-test: coefficient form heat equation, BDF2', COEFFICIENT_TYPE,
                                         coefficient, transient, study=study),
        'eigen': _square_spec('Self-test: weak form eigenvalues of the unit square', WEAK_TYPE, eigen, element=0.1,
                              study=StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': EIGEN_COUNT})),
    }


def _check_heat_eigen(results):
    errors, tolerances = {}, {}
    amplitude = math.exp(-2.0 * math.pi ** 2 * HEAT_DURATION)
    for x, y, feature in ((*PROBE, 'centre_u'), (*OFF_CENTRE, 'off_u')):
        weak = last_value(results['heat_weak'], 'pde', feature)
        errors[f'heat.{feature}'] = abs(weak - amplitude * math.sin(math.pi * x) * math.sin(math.pi * y))
        tolerances[f'heat.{feature}'] = HEAT_TOLERANCE
        errors[f'heat_vs_coefficient.{feature}'] = abs(weak - last_value(results['heat_coefficient'], 'pde', feature))
        tolerances[f'heat_vs_coefficient.{feature}'] = HEAT_AGREEMENT
    measured = sorted(row[1] for row in results['eigen'].result('pde', 'eigenvalues')['rows'])
    expected = square_eigenvalues(EIGEN_COUNT)
    for index, value in enumerate(expected):
        errors[f'lambda_{index + 1}'] = abs(measured[index] / value - 1.0) if index < len(measured) else math.nan
        tolerances[f'lambda_{index + 1}'] = EIGEN_TOLERANCE
    return scaled_worst_result(errors, tolerances, measured=measured, expected=expected)


# ---- weak constraints (Lagrange multiplier v) ----
CONSTRAINT_TOLERANCES = {'linear.u': 1e-6, 'linear.integral': 1e-6, 'sine.u': 2e-3, 'sine.integral': 1e-4}


def _constraint(selection, text):
    return FeatureSpec('constraint', 'weak_constraint', selection, {'multiplier': 'v', 'constraint': text})


def _constraint_runs():
    linear = [_weak(LAPLACE), _walls('0', ['x_lo']), _constraint(['x_hi'], 'u - 1'), *_probes()]
    sine = [_weak(f'{LAPLACE} + 2*pi**2*{SIN_SIN}*test(u)'), _constraint(SQUARE_FACES, 'u'), *_probes()]
    return {'linear': _square_spec('Self-test: weak constraint u = 1 on one face', WEAK_TYPE, linear, n_variables=2),
            'sine': _square_spec('Self-test: weak constraint u = 0 on every face', WEAK_TYPE, sine, n_variables=2)}


def _check_constraint(results):
    errors = {}
    for x, y, feature in ((*PROBE, 'centre_u'), (*OFF_CENTRE, 'off_u')):
        errors[f'linear.u.{feature}'] = abs(last_value(results['linear'], 'pde', feature) - x)
        errors[f'sine.u.{feature}'] = abs(last_value(results['sine'], 'pde', feature)
                                          - math.sin(math.pi * x) * math.sin(math.pi * y))
    linear = results['linear'].result('pde', 'constraint')
    sine = results['sine'].result('pde', 'constraint')
    errors['linear.integral'] = abs(linear['multiplier_integral'] - 1.0)
    errors['sine.integral'] = abs(sine['multiplier_integral'] / -8.0 - 1.0)
    tolerances = {name: CONSTRAINT_TOLERANCES['.'.join(name.split('.')[:2])] for name in errors}
    return scaled_worst_result(errors, tolerances, constraint_rms={'linear': linear['constraint_rms'],
                                                                   'sine': sine['constraint_rms']})


# ---- general form on tetrahedra: div(grad u) = 6, u = x^2 + y^2 + z^2 (P2 exact) ----
CUBE_TOLERANCE = 1e-5


def _cube_runs():
    spec = ModelSpec(
        title='Self-test: general form Poisson on tetrahedra',
        domain=DomainSpec(size_x=1.0, size_y=1.0, size_z=1.0),
        geometry=[GeometrySpec('probe_point', 'point', {'x': CUBE_POINT[0], 'y': CUBE_POINT[1], 'z': CUBE_POINT[2]})],
        physics=[PhysicsSpec('pde', GENERAL_TYPE, settings={'n_variables': 1}, features=[
            FeatureSpec('equation', 'general_form', ['all'],
                        {'equation': 1, 'flux_x': 'ux', 'flux_y': 'uy', 'flux_z': 'uz', 'source': '6'}),
            FeatureSpec('walls', 'dirichlet', CUBE_FACES, {'equation': 1, 'value': 'x**2 + y**2 + z**2'}),
            FeatureSpec('probe', 'pde_probe', ['probe_point'], {'variable': 'u'})])],
        meshes=[MeshSpec(name='mesh', kind=TETRAHEDRON_MESH, mode='uniform', dx=0.25)],
        solver_defaults=cpu_defaults(), study=StudySpec(type=STATIONARY_STUDY))
    return {'cube': spec}


def _check_cube(results):
    expected = sum(value * value for value in CUBE_POINT)
    error = abs(last_value(results['cube'], 'pde', 'probe') - expected)
    return scaled_worst_result({'probe': error}, {'probe': CUBE_TOLERANCE}, expected=expected)


# ---- template ----
WEAK_TEMPLATE_LABEL = 'Weak form PDE: Poisson on a square'
WEAK_TEMPLATE_DESCRIPTION = (
    'A unit square with -div(grad u) = f written as a weak form: -dot(grad(u), grad(test(u))) + f*test(u) with f = '
    '2 pi^2 sin(pi x) sin(pi y), u = 0 on the edges; the exact solution is sin(pi x) sin(pi y), 1 at the centre '
    'probe. Edit the weak expression to write your own equation.')


def weak_template_spec() -> ModelSpec:
    features = [_weak(f'{LAPLACE} + 2*pi**2*{SIN_SIN}*test(u)'), _walls('0'), *_probes()]
    spec = _square_spec('Weak form PDE: Poisson on a square', WEAK_TYPE, features)
    spec.solver_defaults = ModelSpec().solver_defaults
    return spec


SELFTEST_CASES = (
    SelfTestCase(
        name='pde_expression_derivatives', label='PDE forms: exact expression derivatives and form refusals',
        description=(f'No runs. Every derivative rule (model.expression_derivatives) on {len(DERIVATIVE_CASES)} '
                     f'expressions of u at {len(DERIVATIVE_POINTS)} arguments in [0.3, 0.9] (away from kinks) against '
                     'central differences (step 1e-5), error / max(|derivative|, 1) <= '
                     f'{DERIVATIVE_TOLERANCE:g}; every expression function has a rule or a refusal and every rule '
                     'is exercised; malformed weak / boundary / general forms and constraints, and derivatives of '
                     'complex functions, raise with their message; the Laplace weak form compiles to two flux terms '
                     'with constant derivatives. error = number of failed sub-checks, tolerance 0.'),
        specs=no_runs, check=_check_derivatives, max_wall_time=60.0),
    SelfTestCase(
        name='weak_form_poisson_helmholtz', label='Weak form PDE: Poisson and Helmholtz on the unit square',
        description=(f'weak_form_pde, P2 h = 1/8, probes at {PROBE} and {OFF_CENTRE}. poisson: '
                     f'{LAPLACE} - 4*test(u), u = x^2 + y^2 on the edges, P2 exact (tolerance '
                     f"{WEAK_TOLERANCES['poisson']:g}, float32 probes); helmholtz: + 10*u*test(u) + (2 pi^2 - 10) sin "
                     f"sin test(u), u = 0 edges, exact sin(pi x) sin(pi y) (tolerance {WEAK_TOLERANCES['helmholtz']:g}"
                     '). The gpu variant repeats poisson on the gpu backend (host assembly, device state).'),
        specs=_weak_runs, check=_check_weak,
        variants=(SelfTestVariant('gpu', 1.0, backend='gpu', runs=('poisson',)),)),
    SelfTestCase(
        name='pde_forms_agree_nonlinear',
        label='PDE forms: one nonlinear problem in coefficient, general and weak form',
        description=('-div((1 + |grad u|^2) grad u) = -2 - 24 x^2 on the unit square, u = 0 on x_lo, 1 on x_hi, y '
                     'faces insulated, start u = x (the linear interpolant of the wall values; Newton then converges '
                     'quadratically in 6 iterations): the exact u = x^2 is the P2 solution (h = 1/8). coefficient: c = '
                     '1 + ux^2 + uy^2 (finite-difference Newton); general: flux -(1 + ux^2 + uy^2) grad u, source; '
                     'weak: the same as a weak expression (exact symbolic Jacobian). Each against 0.25 / 0.09 at the '
                     f'probes and pairwise, tolerance {AGREE_TOLERANCE:g}; the symbolic runs take at most '
                     f'{AGREE_MAX_NEWTON} Newton iterations.'),
        specs=_agree_runs, check=_check_agree),
    SelfTestCase(
        name='weak_form_heat_and_eigen', label='Weak form PDE: heat equation (BDF2) and utt eigenvalues',
        description=(f'heat_weak: {LAPLACE} - ut*test(u), u = 0 edges, u0 = sin(pi x) sin(pi y), BDF2 dt = '
                     f'{HEAT_DT:g} to t = {HEAT_DURATION:g} s: exp(-2 pi^2 t) u0 at two probes (tolerance '
                     f'{HEAT_TOLERANCE:g}) and the coefficient form run (c = 1, d_a = 1; tolerance {HEAT_AGREEMENT:g}); '
                     f'eigen: {LAPLACE} - utt*test(u), P2 h = 1/10: the {EIGEN_COUNT} eigenvalues omega^2 nearest 0 '
                     f'against pi^2 (m^2 + n^2), relative tolerance {EIGEN_TOLERANCE:g}.'),
        specs=_heat_eigen_runs, check=_check_heat_eigen),
    SelfTestCase(
        name='weak_form_constraint', label='Weak form PDE: weak constraints by Lagrange multipliers',
        description=('n_variables = 2, multiplier v. linear: Laplace, u = 0 on x_lo (Dirichlet), weak constraint u - '
                     '1 = 0 on x_hi, y faces insulated: u = x (tolerance 1e-6) and the multiplier n . grad u = 1, its '
                     'integral over x_hi 1 (1e-6); sine: -lap u = 2 pi^2 sin sin with the weak constraint u = 0 on '
                     'all four faces and no Dirichlet boundary: u = sin(pi x) sin(pi y) (2e-3 at the probes) and the '
                     'multiplier integral = -int f = -8 (relative 1e-4). P2 h = 1/8.'),
        specs=_constraint_runs, check=_check_constraint),
    SelfTestCase(
        name='general_form_poisson_tetrahedra', label='General form PDE: Poisson on tetrahedra',
        description=('div(Gamma) = 6 with Gamma = grad u (flux_x, flux_y, flux_z = ux, uy, uz) on the unit cube, u = '
                     f'x^2 + y^2 + z^2 on its faces, P2 tetrahedra h = 1/4 (exact), probe at {CUBE_POINT}, tolerance '
                     f'{CUBE_TOLERANCE:g}; the gpu variant repeats it on the gpu backend.'),
        specs=_cube_runs, check=_check_cube, variants=(_GPU_VARIANT,)),
)
