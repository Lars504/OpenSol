"""coefficient_form_pde self-tests against analytic solutions on the unit square / cube: manufactured Poisson
(P2 exact for a quadratic, P1 on sin sin), transient heat (BDF2) and wave (Newmark) decay of the fundamental mode,
the Dirichlet eigenvalues pi^2 (m^2 + n^2) of the square, a nonlinear c = 1 + u^2 problem by Newton and Picard, a
coupled two-variable system (biharmonic split), Poisson on tetrahedra, a field_transfer chain (one PDE's u as the source
of another) and the Newton run on cuDSS. Also the 'pde_poisson_square' template. Registered by definition.register."""
import math

from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import EIGENFREQUENCY_STUDY, STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import (SubChecks, cpu_defaults, last_value, scaled_worst_result, skip_without_cudss,
                                       solver_role, with_direct_node)
from ...model.spec import (CouplingSpec, DomainSpec, FeatureSpec, GeometrySpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)

TYPE_NAME = 'coefficient_form_pde'   # = definition.TYPE_NAME (definition imports this module)
SQUARE_FACES = ['x_lo', 'x_hi', 'y_lo', 'y_hi']
CUBE_FACES = SQUARE_FACES + ['z_lo', 'z_hi']
SIN_SIN = 'sin(pi*x)*sin(pi*y)'
PROBE = (0.5, 0.5)
OFF_CENTRE = (0.3, 0.6)


def _square_spec(title, features, settings=None, element=0.125, study=None, extra_points=(), n_variables=1,
                 name='pde', extra_physics=(), couplings=()):
    """Unit square, triangles of size `element`, one coefficient_form_pde `name`, probe points 'centre' and
    'off_centre'."""
    points = [GeometrySpec('centre', 'point', {'x': PROBE[0], 'y': PROBE[1]}),
              GeometrySpec('off_centre', 'point', {'x': OFF_CENTRE[0], 'y': OFF_CENTRE[1]}), *extra_points]
    return ModelSpec(
        title=title, domain=DomainSpec(size_x=1.0, size_y=1.0), geometry=points,
        physics=[PhysicsSpec(name, TYPE_NAME, settings={'n_variables': n_variables, **(settings or {})},
                             features=features), *extra_physics],
        couplings=list(couplings),
        meshes=[MeshSpec(name='mesh', kind=TRIANGLE_MESH, mode='uniform', dx=element)],
        solver_defaults=cpu_defaults(), study=study or StudySpec(type=STATIONARY_STUDY))


def _probes(variable='u'):
    return [FeatureSpec(f'centre_{variable}', 'pde_probe', ['centre'], {'variable': variable}),
            FeatureSpec(f'off_{variable}', 'pde_probe', ['off_centre'], {'variable': variable})]


def _coefficients(equation=1, **values):
    return FeatureSpec(f'coefficients_{equation}', 'coefficients', ['all'], {'equation': equation, **values})


def _walls(value='0', equation=1, faces=None):
    return FeatureSpec(f'walls_{equation}', 'dirichlet', faces or SQUARE_FACES, {'equation': equation, 'value': value})


# ---- Poisson ----
POISSON_TOLERANCES = {'quadratic_p2': 1e-6, 'sin_p1': 2e-2, 'sin_p2': 2e-3}


def _poisson_runs():
    # quadratic u = x^2 + y^2: -div grad u = -4, P2 reproduces it exactly (float32 probe)
    quadratic = [_coefficients(c='1', f='-4'), _walls('x**2 + y**2'), *_probes()]
    sine = [_coefficients(c='1', f=f'2*pi**2*{SIN_SIN}'), _walls('0'), *_probes()]
    return {
        'quadratic_p2': _square_spec('Self-test: PDE Poisson, quadratic (P2 exact)', quadratic),
        'sin_p1': _square_spec('Self-test: PDE Poisson, sin sin (P1)', sine, {'discretization': 'linear'},
                               element=1.0 / 24.0),
        'sin_p2': _square_spec('Self-test: PDE Poisson, sin sin (P2)', sine),
    }


def _check_poisson(results):
    errors = {}
    for x, y, feature in ((*PROBE, 'centre_u'), (*OFF_CENTRE, 'off_u')):
        errors[f'quadratic_p2.{feature}'] = abs(last_value(results['quadratic_p2'], 'pde', feature) - (x * x + y * y))
        exact = math.sin(math.pi * x) * math.sin(math.pi * y)
        for run in ('sin_p1', 'sin_p2'):
            errors[f'{run}.{feature}'] = abs(last_value(results[run], 'pde', feature) - exact)
    tolerances = {name: POISSON_TOLERANCES[name.split('.')[0]] for name in errors}
    return scaled_worst_result(errors, tolerances)


# ---- transient heat (BDF2) and wave (Newmark) of the fundamental mode ----
HEAT_DT, HEAT_DURATION = 1e-3, 0.05
WAVE_DT, WAVE_DURATION = 2e-3, 0.5
TIME_TOLERANCES = {'heat': 2e-3, 'wave': 2e-3}


def _time_runs():
    transient = {'time_mode': 'transient', 'time_scheme': 'bdf2'}
    heat = [_coefficients(c='1', d_a='1'), _walls('0'),
            FeatureSpec('start', 'initial_values', ['all'], {'equation': 1, 'value': SIN_SIN, 'rate': '0'}),
            *_probes()]
    wave = [_coefficients(c='1', e_a='1'), _walls('0'),
            FeatureSpec('start', 'initial_values', ['all'], {'equation': 1, 'value': SIN_SIN, 'rate': '0'}),
            *_probes()]
    return {
        'heat': _square_spec('Self-test: PDE heat equation, BDF2', heat, {**transient, 'time_step': HEAT_DT},
                             study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': HEAT_DURATION,
                                                                                  'n_snapshots': 1})),
        'wave': _square_spec('Self-test: PDE wave equation, Newmark', wave, {**transient, 'time_step': WAVE_DT},
                             study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': WAVE_DURATION,
                                                                                  'n_snapshots': 1})),
    }


def _check_time(results):
    rate = 2.0 * math.pi ** 2
    expected = {'heat': math.exp(-rate * HEAT_DURATION), 'wave': math.cos(math.sqrt(rate) * WAVE_DURATION)}
    errors = {}
    for run, amplitude in expected.items():
        for x, y, feature in ((*PROBE, 'centre_u'), (*OFF_CENTRE, 'off_u')):
            exact = amplitude * math.sin(math.pi * x) * math.sin(math.pi * y)
            errors[f'{run}.{feature}'] = abs(last_value(results[run], 'pde', feature) - exact)
    return scaled_worst_result(errors, {name: TIME_TOLERANCES[name.split('.')[0]] for name in errors},
                               expected_amplitudes=expected)


# ---- eigenvalues of the unit square ----
EIGEN_COUNT = 6
EIGEN_TOLERANCE = 1e-3   # relative; P2, h = 1/10: O(h^4) eigenvalue error ~1e-5 for the lowest modes


def _eigen_runs():
    features = [_coefficients(c='1', d_a='1'), _walls('0'), FeatureSpec('eigenvalues', 'eigenvalue_table', [], {})]
    return {'square': _square_spec('Self-test: PDE eigenvalues of the unit square', features, element=0.1,
                                   study=StudySpec(type=EIGENFREQUENCY_STUDY,
                                                   settings={'n_resonances': EIGEN_COUNT}))}


def square_eigenvalues(count) -> list:
    """The `count` lowest pi^2 (m^2 + n^2), m, n >= 1, with multiplicity."""
    values = sorted(math.pi ** 2 * (m * m + n * n) for m in range(1, 8) for n in range(1, 8))
    return values[:count]


def _check_eigen(results):
    rows = results['square'].result('pde', 'eigenvalues')['rows']
    measured = sorted(row[1] for row in rows)
    expected = square_eigenvalues(EIGEN_COUNT)
    errors = {f'lambda_{index + 1}': (abs(measured[index] / value - 1.0) if index < len(measured) else math.nan)
              for index, value in enumerate(expected)}
    return scaled_worst_result(errors, {name: EIGEN_TOLERANCE for name in errors}, measured=measured,
                               expected=expected)


# ---- nonlinear c = 1 + u^2 (exact u = x) ----
NONLINEAR_TOLERANCE = 1e-6


def _nonlinear_runs():
    features = [_coefficients(c='1 + u**2', f='-2*x'), _walls('x', faces=['x_lo', 'x_hi']),
                FeatureSpec('start', 'initial_values', ['all'], {'equation': 1, 'value': '0', 'rate': '0'}),
                *_probes()]
    return {method: _square_spec(f'Self-test: PDE nonlinear diffusion, {method}', features,
                                 {'nonlinear_method': method, 'max_iterations': 60, 'tolerance': 1e-10})
            for method in ('newton', 'picard')}


def _check_nonlinear(results):
    errors = {f'{run}.{feature}': abs(last_value(results[run], 'pde', feature) - x)
              for run in ('newton', 'picard') for x, feature in ((PROBE[0], 'centre_u'), (OFF_CENTRE[0], 'off_u'))}
    return scaled_worst_result(errors, {name: NONLINEAR_TOLERANCE for name in errors})


def _device_newton_runs():
    if skip_without_cudss() is not None:
        return {}
    spec = with_direct_node(_nonlinear_runs()['newton'], 'cudss')
    spec.solver_defaults.backend = 'gpu'
    return {'newton': spec}


def _check_device_newton(results):
    skipped = skip_without_cudss()
    if skipped is not None:
        return skipped
    run = results['newton']
    checks = SubChecks()
    for x, feature in ((PROBE[0], 'centre_u'), (OFF_CENTRE[0], 'off_u')):
        checks.add_error(feature, abs(last_value(run, 'pde', feature) - x), NONLINEAR_TOLERANCE)
    counters = solver_role(run, 'pde', 'linear')['counters']
    checks.add('back end', counters['back_end'] == 'cudss', counters['back_end'])
    checks.add_bound('factorisations', counters['factorizations'], 2, at_least=True)
    checks.add_bound('plans', counters['cudss_plans'], 1)
    return checks.result()


# ---- coupled system: -lap u = v, -lap v = 4 pi^4 sin sin (u = sin sin, v = 2 pi^2 sin sin) ----
SYSTEM_TOLERANCE = 2e-3   # relative to the amplitudes 1 and 2 pi^2 (P2, h = 1/10)


def _system_runs():
    features = [_coefficients(1, c='1', f='v'), _coefficients(2, c='1', f=f'4*pi**4*{SIN_SIN}'),
                _walls('0', 1), _walls('0', 2), *_probes('u'), *_probes('v')]
    return {'system': _square_spec('Self-test: PDE two-variable system', features, element=0.1, n_variables=2)}


def _check_system(results):
    run = results['system']
    errors = {}
    for x, y, suffix in ((*PROBE, 'centre'), (*OFF_CENTRE, 'off')):
        shape = math.sin(math.pi * x) * math.sin(math.pi * y)
        errors[f'u_{suffix}'] = abs(last_value(run, 'pde', f'{suffix}_u') - shape)
        errors[f'v_{suffix}'] = abs(last_value(run, 'pde', f'{suffix}_v') / (2.0 * math.pi ** 2) - shape)
    return scaled_worst_result(errors, {name: SYSTEM_TOLERANCE for name in errors})


# ---- Poisson on tetrahedra (u = x^2 + y^2 + z^2, P2 exact) ----
CUBE_TOLERANCE = 1e-5
CUBE_POINT = (0.5, 0.4, 0.3)


def _cube_runs():
    spec = ModelSpec(
        title='Self-test: PDE Poisson on tetrahedra',
        domain=DomainSpec(size_x=1.0, size_y=1.0, size_z=1.0),
        geometry=[GeometrySpec('probe_point', 'point', {'x': CUBE_POINT[0], 'y': CUBE_POINT[1], 'z': CUBE_POINT[2]})],
        physics=[PhysicsSpec('pde', TYPE_NAME, settings={'n_variables': 1}, features=[
            _coefficients(c='1', f='-6'),
            FeatureSpec('walls', 'dirichlet', CUBE_FACES, {'equation': 1, 'value': 'x**2 + y**2 + z**2'}),
            FeatureSpec('probe', 'pde_probe', ['probe_point'], {'variable': 'u'})])],
        meshes=[MeshSpec(name='mesh', kind=TETRAHEDRON_MESH, mode='uniform', dx=0.25)],
        solver_defaults=cpu_defaults(), study=StudySpec(type=STATIONARY_STUDY))
    return {'cube': spec}


def _check_cube(results):
    expected = sum(value * value for value in CUBE_POINT)
    error = abs(last_value(results['cube'], 'pde', 'probe') - expected)
    return scaled_worst_result({'probe': error}, {'probe': CUBE_TOLERANCE}, expected=expected)


# ---- field_transfer chain: pde u -> coupled_1 of a second PDE ----
CHAIN_TOLERANCE = 1e-2   # the source is the element mean of u (P0): O(h^2) at h = 1/16


def _chain_runs():
    first = [_coefficients(c='1', f=f'2*pi**2*{SIN_SIN}'), _walls('0')]
    second = PhysicsSpec('pde2', TYPE_NAME, settings={'n_variables': 1}, features=[
        _coefficients(c='1', f='2*pi**2*coupled_1'), _walls('0'), *_probes()])
    coupling = CouplingSpec('u_to_pde2', 'field_transfer', 'pde', 'pde2',
                            params={'source_field': 'u', 'target_slot': 'coupled_1', 'expression': 'value'})
    return {'chain': _square_spec('Self-test: PDE field as the source of another PDE', first, element=1.0 / 16.0,
                                  extra_physics=(second,), couplings=(coupling,))}


def _check_chain(results):
    errors = {feature: abs(last_value(results['chain'], 'pde2', feature)
                           - math.sin(math.pi * x) * math.sin(math.pi * y))
              for x, y, feature in ((*PROBE, 'centre_u'), (*OFF_CENTRE, 'off_u'))}
    return scaled_worst_result(errors, {name: CHAIN_TOLERANCE for name in errors})


# ---- template ----
POISSON_TEMPLATE_LABEL = 'Coefficient form PDE: Poisson on a square'
POISSON_TEMPLATE_DESCRIPTION = (
    'A unit square with -div(c grad u) = f written as a coefficient form PDE (c = 1, f = 2 pi^2 sin(pi x) sin(pi y)) '
    'and u = 0 on the edges; the exact solution is sin(pi x) sin(pi y), 1 at the centre probe. Change the '
    'coefficients to write your own equation.')


def poisson_template_spec() -> ModelSpec:
    features = [_coefficients(c='1', f=f'2*pi**2*{SIN_SIN}'), _walls('0'), *_probes()]
    spec = _square_spec('Coefficient form PDE: Poisson on a square', features)
    spec.solver_defaults = ModelSpec().solver_defaults
    return spec


SELFTEST_CASES = (
    SelfTestCase(
        name='pde_poisson_manufactured', label='Coefficient form PDE: manufactured Poisson',
        description=('-div grad u = f on the unit square with Dirichlet edges. quadratic_p2: u = x^2 + y^2 (f = -4), '
                     f"P2 h = 1/8 reproduces it exactly (tolerance {POISSON_TOLERANCES['quadratic_p2']:g}, float32 "
                     'probes); sin_p1 / sin_p2: u = sin(pi x) sin(pi y) (f = 2 pi^2 u), P1 h = 1/24 and P2 h = 1/8 '
                     f"(tolerances {POISSON_TOLERANCES['sin_p1']:g} / {POISSON_TOLERANCES['sin_p2']:g}: nodal errors "
                     'O(h^2) / O(h^3)). Probes at (0.5, 0.5) and (0.3, 0.6).'),
        specs=_poisson_runs, check=_check_poisson),
    SelfTestCase(
        name='pde_heat_wave_mode', label='Coefficient form PDE: heat (BDF2) and wave (Newmark) of a mode',
        description=('Fundamental mode u0 = sin(pi x) sin(pi y) with u = 0 edges (P2, h = 1/8). heat: d_a = 1, c = 1: '
                     f'u = exp(-2 pi^2 t) u0 at t = {HEAT_DURATION:g} s (BDF2, dt = {HEAT_DT:g}); wave: e_a = 1, c = 1: '
                     f'u = cos(sqrt(2) pi t) u0 at t = {WAVE_DURATION:g} s (Newmark, dt = {WAVE_DT:g}). Absolute '
                     f"errors at two probes, tolerances {TIME_TOLERANCES['heat']:g} / {TIME_TOLERANCES['wave']:g} "
                     '(time error (lambda dt)^2 lambda t / 12 ~ 1e-4).'),
        specs=_time_runs, check=_check_time),
    SelfTestCase(
        name='pde_square_eigenvalues', label='Coefficient form PDE: eigenvalues of the unit square',
        description=(f'-lap u = lambda u (d_a = 1) with u = 0 edges, P2 h = 1/10, the {EIGEN_COUNT} eigenvalues nearest '
                     '0 against pi^2 (m^2 + n^2) (2, 5, 5, 8, 10, 10 pi^2), relative tolerance '
                     f'{EIGEN_TOLERANCE:g} (P2 eigenvalue error O(h^4)).'),
        specs=_eigen_runs, check=_check_eigen),
    SelfTestCase(
        name='pde_nonlinear_diffusion', label='Coefficient form PDE: nonlinear diffusion by Newton and Picard',
        description=('-div((1 + u^2) grad u) = -2 x with u = x on x_lo / x_hi, insulated y faces, from u = 0: the exact '
                     'u = x is linear, so P2 reproduces it; Newton (finite-difference coefficient derivatives) and '
                     f'Picard both converge to it (tolerance {NONLINEAR_TOLERANCE:g} at two probes).'),
        specs=_nonlinear_runs, check=_check_nonlinear),
    SelfTestCase(
        name='pde_nonlinear_cudss', label='Coefficient form PDE: Newton on a refreshed cuDSS factor (GPU)',
        description=('The Newton run of pde_nonlinear_diffusion on the gpu backend with the cudss back end: the same '
                     f'exact u = x at both probes (tolerance {NONLINEAR_TOLERANCE:g}), at least two factorisations and '
                     'one cuDSS plan (every later Jacobian refreshes the first factor). Skipped without cuDSS. '
                     'measured = error = failed sub-checks, tolerance 0.'),
        specs=_device_newton_runs, check=_check_device_newton, backends=('gpu',)),
    SelfTestCase(
        name='pde_two_variable_system', label='Coefficient form PDE: coupled two-variable system',
        description=('-lap u = v, -lap v = 4 pi^4 sin(pi x) sin(pi y), u = v = 0 on the edges (biharmonic split): u = '
                     'sin sin, v = 2 pi^2 sin sin; P2 h = 1/10; errors relative to the amplitudes, tolerance '
                     f'{SYSTEM_TOLERANCE:g}. The f = v cross term goes through the Newton finite-difference Jacobian.'),
        specs=_system_runs, check=_check_system),
    SelfTestCase(
        name='pde_poisson_tetrahedra', label='Coefficient form PDE: Poisson on tetrahedra',
        description=('-lap u = -6 on the unit cube with u = x^2 + y^2 + z^2 on its faces, P2 tetrahedra h = 1/4 '
                     f'(exact for the quadratic), probe at {CUBE_POINT} evaluated in its element, tolerance '
                     f'{CUBE_TOLERANCE:g}.'),
        specs=_cube_runs, check=_check_cube),
    SelfTestCase(
        name='pde_field_transfer_chain', label='Coefficient form PDE: one PDE field as the source of another',
        description=('pde solves -lap u = 2 pi^2 sin sin (u = sin sin); field_transfer copies its element-mean u into '
                     'coupled_1 of pde2, which solves -lap w = 2 pi^2 coupled_1, so w = sin sin up to the P0 source '
                     f'error O(h^2) (h = 1/16, tolerance {CHAIN_TOLERANCE:g}).'),
        specs=_chain_runs, check=_check_chain),
)
