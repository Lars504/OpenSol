"""Self-tests of the viscoelastic law of the nonlinear solids (viscoelastic_laws.py, cure.py; definition_nonlinear_solid
registers them): the law alone at a few points (relaxation, constant strain rate, temperature shift, cure kinetics,
stiffening, tangent), and an axisymmetric bar of a few P1 elements that cures, shrinks and vitrifies while it cools
between fixed ends, against a scalar integration written independently here."""
import math

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...model.schema import TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import cpu_defaults, float32_value, no_runs, scaled_worst_result
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)

_PHYSICS = 'structure'

# ---- nonlinear_solid_viscoelastic_law: constitutive.evaluate alone at _STRAINS (xx, yy, zz, xy).
# 'relaxation': the strain at once (a step of length 0), then a hold in _HOLD_STEPS far longer than the shortest
# relaxation time: s = 2 G(t) dev e + K(t) tr e, G(t) = G_0 + sum G_i exp(-t / tau_i); dissipated sum (1 - exp(-2 t /
# tau_i)) (G_i |dev e|^2 + K_i (tr e)^2 / 2).
# 'constant rate': e = r t in uneven steps: s = 2 dev r (G_0 t + sum G_i tau_i (1 - exp(-t / tau_i))) + bulk; dissipated
# sum (2 G_i |dev r|^2 + K_i (tr r)^2) tau_i (t - 2 tau_i (1 - exp(-t / tau_i)) + tau_i / 2 (1 - exp(-2 t / tau_i))).
# 'relaxed': a stationary step returns 2 G_0 dev e + K_0 tr e.
# 'shift': one branch, one step over a temperature ramp: -tau ln(h / h_0) = int dt / a_T, by Simpson's rule here.
# 'n-th order': dp/dt = k (1 - p)^n at constant T in one step, 1 - p = (1 + (n - 1) k t)^(-1 / (n - 1)).
# 'autocatalytic': dp/dt = k p (1 - p), p = 1 / (1 + (1 / p_0 - 1) exp(-k t)), one step each.
# 'stiffening': stretched below the gel point, cured at constant strain: the stress stays; a further strain meets g(p) x
# the full moduli. 'shrinkage': cured at constant strain without stiffening: s = K_0 s_v (p - p_0) 1.
# 'tangent': the law is linear in the strain, so central differences of any step are exact to round-off.
_MODULI = (1e9, 0.4)                                                       # relaxed E [Pa], nu
_BRANCHES = ((1.0, 4e8, 1e9), (100.0, 2e8, 0.0), (3.0, 0.0, 5e8))          # tau [s], G [Pa], K [Pa]
_STRAINS = np.array([[1e-3, -2e-3, 5e-4, 2e-3], [2e-3, 2e-3, 2e-3, 0.0], [0.0, 0.0, 0.0, 1e-3]])
_HOLD_STEPS = (0.3, 7.0, 200.0)
_RATE_STEPS = (0.4, 3.0, 40.0)
_SHIFT = {'shift_reference_temperature': 400.0, 'wlf_c1': 17.44, 'wlf_c2': 51.6, 'shift_q_over_r': 2e4}
_RAMPS = ((360.0, 430.0), (430.0, 360.0), (390.0, 390.0))                  # [K] start, end of the step
_CURE = {'relaxation_branches': None, 'cure_model': 'kamal', 'cure_rate_1': 2e7, 'cure_q_over_r_1': 8000.0,
         'cure_order_n': 1.5, 'initial_degree_of_cure': 0.0}
_CURE_TEMPERATURE = 420.0
_TOLERANCES = {'relaxation': 1e-10, 'constant rate': 1e-10, 'relaxation work': 1e-10, 'constant rate work': 1e-9,
               'relaxed': 1e-10, 'shift wlf_arrhenius': 6e-3, 'shift arrhenius': 1e-3, 'n-th order': 1e-10,
               'autocatalytic': 3e-4, 'stiffening': 1e-10, 'stiffened increment': 1e-10, 'shrinkage': 1e-10,
               'tangent': 1e-8}


def _law(values) -> tuple:
    """(Parameters, checked constants) of the law with the relaxed moduli _MODULI."""
    from . import constitutive
    constants = constitutive.checked_constants('viscoelastic', {'relaxation_branches': _BRANCHES, **values}, None)
    return constitutive.Parameters(youngs_modulus=_MODULI[0], poisson_ratio=_MODULI[1], **constants), constants


def _relaxed_moduli() -> tuple:
    youngs, poisson = _MODULI
    return youngs / (3.0 * (1.0 - 2.0 * poisson)), youngs / (2.0 * (1.0 + poisson))


def _rows(strains) -> np.ndarray:
    """F rows (full layout) of strains (N, 4: xx, yy, zz, xy)."""
    from . import constitutive
    rows = constitutive.identity(constitutive.FULL, len(strains))
    rows[:, 0] += strains[:, 0]
    rows[:, 4] += strains[:, 1]
    rows[:, 8] += strains[:, 2]
    rows[:, 1] += 2.0 * strains[:, 3]
    return rows


def _split(strains) -> tuple:
    """(dev e (N, 3, 3), tr e (N,)) of strains (N, 4)."""
    tensor = np.zeros((len(strains), 3, 3))
    for axis in range(3):
        tensor[:, axis, axis] = strains[:, axis]
    tensor[:, 0, 1] = tensor[:, 1, 0] = strains[:, 3]
    trace = strains[:, :3].sum(axis=1)
    return tensor - trace[:, None, None] / 3.0 * np.eye(3), trace


def _stress(deviator, trace, shear, bulk) -> np.ndarray:
    return 2.0 * shear * deviator + bulk * trace[:, None, None] * np.eye(3)


def _misfit(measured, expected) -> float:
    return float(np.abs(measured - expected).max() / np.abs(expected).max())


def _march(values, strains_and_steps) -> tuple:
    """(Cauchy stress, history) after the (strains, LawStep) entries, from rest."""
    from . import constitutive
    parameters, constants = _law(values)
    history = constitutive.initial_history('viscoelastic', len(strains_and_steps[0][0]), constants)
    for strains, step in strains_and_steps:
        _, _, history, cauchy = constitutive.evaluate('viscoelastic', _rows(strains), parameters, history, step)
    return cauchy, history


def _maxwell_errors() -> dict:
    from .constitutive import LawStep
    bulk, shear = _relaxed_moduli()
    deviator, trace = _split(_STRAINS)
    square = np.einsum('nij,nij->n', deviator, deviator)
    cauchy, history = _march({}, [(_STRAINS, LawStep(0.0)), *((_STRAINS, LawStep(step)) for step in _HOLD_STEPS)])
    time = sum(_HOLD_STEPS)
    left = [math.exp(-time / tau) for tau, _, _ in _BRANCHES]
    expected = _stress(deviator, trace, shear + sum(g * rest for (_, g, _), rest in zip(_BRANCHES, left)),
                       bulk + sum(k * rest for (_, _, k), rest in zip(_BRANCHES, left)))
    work = sum((1.0 - rest * rest) * (g * square + 0.5 * k * trace ** 2) for (_, g, k), rest in zip(_BRANCHES, left))
    errors = {'relaxation': _misfit(cauchy, expected), 'relaxation work': _misfit(history['inelastic_work'], work)}

    time, entries = 0.0, []
    for step in _RATE_STEPS:
        time += step
        entries.append((time * _STRAINS, LawStep(step)))
    cauchy, history = _march({}, entries)
    grown = [tau * -math.expm1(-time / tau) for tau, _, _ in _BRANCHES]
    expected = _stress(deviator, trace, shear * time + sum(g * part for (_, g, _), part in zip(_BRANCHES, grown)),
                       bulk * time + sum(k * part for (_, _, k), part in zip(_BRANCHES, grown)))
    work = sum((2.0 * g * square + k * trace ** 2) * tau
               * (time - 2.0 * part - 0.5 * tau * math.expm1(-2.0 * time / tau))
               for (tau, g, k), part in zip(_BRANCHES, grown))
    errors.update({'constant rate': _misfit(cauchy, expected),
                   'constant rate work': _misfit(history['inelastic_work'], work)})
    cauchy, _ = _march({}, [(0.5 * _STRAINS, LawStep(0.0, relaxed=True)), (_STRAINS, LawStep(0.0, relaxed=True))])
    errors['relaxed'] = _misfit(cauchy, _stress(deviator, trace, shear, bulk))
    return errors


def _speed(model, temperature):
    """1 / a_T of the constants _SHIFT."""
    reference = _SHIFT['shift_reference_temperature']
    arrhenius = np.exp(_SHIFT['shift_q_over_r'] * (1.0 / reference - 1.0 / temperature))
    if model == 'arrhenius':
        return arrhenius
    distance = np.maximum(temperature - reference, 0.0)
    return np.where(temperature < reference, arrhenius,
                    10.0 ** (_SHIFT['wlf_c1'] * distance / (_SHIFT['wlf_c2'] + distance)))


def _simpson(values, length) -> np.ndarray:
    """Integral over `length` of samples (.., 2 n + 1) at equal distances."""
    count = values.shape[-1] - 1
    weights = np.where(np.arange(count + 1) % 2 == 1, 4.0, 2.0)
    weights[0] = weights[-1] = 1.0
    return values @ weights * (length / (3.0 * count))


def _shift_error(model) -> float:
    from .constitutive import LawStep
    start, end = np.array(_RAMPS).T
    duration = 50.0
    ramps = start[:, None] + (end - start)[:, None] * np.linspace(0.0, 1.0, 7001)
    reduced = _simpson(_speed(model, ramps), duration)
    strains = np.tile(_STRAINS[2], (len(_RAMPS), 1))   # pure shear
    worst = 0.0
    for index, expected in enumerate(reduced.tolist()):   # a relaxation time that leaves exp(-1) of each ramp's stress
        values = {**_SHIFT, 'shift_model': model, 'relaxation_branches': ((expected, 1e9, 0.0),)}
        _, history = _march(values, [(strains, LawStep(0.0, start, start)), (strains, LawStep(duration, start, end))])
        left = history['branch_deviator'][index, 1, 3] / (2e9 * strains[index, 3])
        worst = max(worst, abs(-math.log(left) - 1.0))
    return worst


def _cure_errors() -> dict:
    from .constitutive import LawStep
    from .cure import advance_cure
    bulk, shear = _relaxed_moduli()
    deviator, trace = _split(_STRAINS)
    temperature = _CURE_TEMPERATURE
    rate = _CURE['cure_rate_1'] * math.exp(-_CURE['cure_q_over_r_1'] / temperature)
    time = 3.0 / rate
    cured = 1.0 - (1.0 + 0.5 * 3.0) ** -2.0                       # n = 1.5, k t = 3
    at_once, hold = LawStep(0.0, temperature, temperature), LawStep(time, temperature, temperature)
    cauchy, history = _march({**_CURE, 'cure_shrinkage': 0.03}, [(0.0 * _STRAINS, hold)])
    errors = {'n-th order': _misfit(history['degree_of_cure'], np.full(len(_STRAINS), cured)),
              'shrinkage': _misfit(cauchy, bulk * 0.03 * cured * np.tile(np.eye(3), (len(_STRAINS), 1, 1)))}

    products, starts = np.array([0.5, 6.0, 12.0, 1e6]), np.array([1e-3, 1e-3, 1e-2, 0.5])
    errors['autocatalytic'] = float(np.abs(advance_cure(starts, 0.0, products, 1.0, 1.0)
                                           - 1.0 / (1.0 + (1.0 / starts - 1.0) * np.exp(-products))).max())

    gel, uncured, exponent = 0.4, 0.05, 2.0
    growing = {**_CURE, 'modulus_growth': 'shear_and_bulk', 'gel_degree_of_cure': gel,
               'uncured_modulus_fraction': uncured, 'modulus_growth_exponent': exponent}
    soft, _ = _march(growing, [(_STRAINS, at_once), (_STRAINS, hold)])
    before = _stress(deviator, trace, uncured * shear, uncured * bulk)
    errors['stiffening'] = _misfit(soft, before)
    share = uncured + (1.0 - uncured) * ((cured ** 2 - gel ** 2) / (1.0 - gel ** 2)) ** exponent
    stiff, _ = _march(growing, [(_STRAINS, at_once), (_STRAINS, hold), (3.0 * _STRAINS, at_once)])
    errors['stiffened increment'] = _misfit(stiff, before + _stress(2.0 * deviator, 2.0 * trace, share * shear,
                                                                   share * bulk))
    return errors


def _tangent_error() -> float:
    from . import constitutive
    rng = np.random.default_rng(2028)
    count, distance = 4, 1e-3
    parameters, constants = _law({**_SHIFT, 'shift_model': 'wlf_arrhenius', 'cure_model': 'kamal', 'cure_rate_1': 1e6,
                                  'cure_q_over_r_1': 8000.0, 'cure_rate_2': 2e7, 'cure_q_over_r_2': 8000.0,
                                  'cure_shrinkage': 0.02, 'modulus_growth': 'shear'})
    start = np.linspace(380.0, 430.0, count)
    step = constitutive.LawStep(2.0, start, start + 7.0)
    worst = 0.0
    for size in (constitutive.REDUCED, constitutive.FULL):
        history = constitutive.initial_history('viscoelastic', count, constants)
        first, base = (constitutive.identity(size, count) + 0.01 * rng.uniform(-1.0, 1.0, (count, size))
                       for _ in range(2))
        history = constitutive.evaluate('viscoelastic', first, parameters, history, step)[2]
        tangent = constitutive.evaluate('viscoelastic', base, parameters, history, step)[1]
        for column in range(size):
            shift = np.zeros(size)
            shift[column] = distance
            upper, lower = (constitutive.evaluate('viscoelastic', base + sign * shift, parameters, history, step)[0]
                            for sign in (1.0, -1.0))
            worst = max(worst, float(np.abs((upper - lower) / (2.0 * distance) - tangent[:, :, column]).max()
                                     / np.abs(tangent).max()))
    return worst


def _check_law(results_by_name):
    errors = {**_maxwell_errors(), **_cure_errors(), 'tangent': _tangent_error(),
              **{f'shift {model}': _shift_error(model) for model in ('wlf_arrhenius', 'arrhenius')}}
    return scaled_worst_result(errors, dict(_TOLERANCES))


# ---- nonlinear_solid_viscoelastic_bar: an axisymmetric bar (radius 1 mm, length 2 mm, P1), its ends held axially, free
# sideways, cools from its cure temperature 440 K to 340 K in 20 s through T_r = T_g = 400 K while it cures (Kamal,
# stiffening in shear) and shrinks: mechanical axial strain -(thermal + shrinkage), radial stress 0. Reference: the
# branch recursion with the steps of the model, its reduced time by Simpson's rule, the cure by RK4, g by its mean over
# the RK4 nodes. The values are illustrative, no material's.
_BAR = (1e-3, 2e-3)
_BAR_CELL = 0.5e-3
_BAR_MATERIAL = (1e9, 0.45, 2e-5)              # relaxed E [Pa], nu, alpha below T_g [1/K]
_BAR_START, _BAR_COOLING = 440.0, 100.0        # [K]
_BAR_STEP, _BAR_TIME = 1.0, 20.0               # [s]
_BAR_LAW = {'relaxation_branches': [[1e2, 1e9, 0.0], [1e5, 1.5e9, 1e9]], 'shift_model': 'wlf_arrhenius',
            'shift_reference_temperature': 400.0, 'wlf_c1': 17.44, 'wlf_c2': 51.6, 'shift_q_over_r': 3e4,
            'glass_transition_temperature': 400.0, 'expansion_above_transition': 7e-5,
            'cure_model': 'kamal', 'cure_rate_1': 1e6, 'cure_q_over_r_1': 8000.0, 'cure_rate_2': 2e7,
            'cure_q_over_r_2': 8000.0, 'cure_order_m': 1.0, 'cure_order_n': 1.2, 'initial_degree_of_cure': 0.3,
            'cure_shrinkage': 0.02, 'modulus_growth': 'shear', 'gel_degree_of_cure': 0.5,
            'uncured_modulus_fraction': 0.05}   # exponent 8/3: the default
_BAR_TOLERANCES = {'stress': 5e-3, 'cure': 1e-3}
_BAR_SUBSTEPS = 40


def _bar_specs():
    features = [FeatureSpec('base', 'roller', ['y_lo']),
                FeatureSpec('end', 'displacement', ['y_hi'], {'u_x': None, 'u_y': 0.0}),
                FeatureSpec('cooling', 'temperature_change', ['all'],
                            {'delta_T': -_BAR_COOLING, 'time_factor': f't/{_BAR_TIME!r}'}),
                FeatureSpec('stress', 'solid_probe', ['p'], {'component': 'stress_yy'}),
                FeatureSpec('cure', 'solid_average', ['all'], {'component': 'degree_of_cure'})]
    youngs, poisson, alpha = _BAR_MATERIAL
    return {'bar': ModelSpec(
        title='Self-test: nonlinear solid, bar that cures and cools between fixed ends',
        domain=DomainSpec(size_x=_BAR[0], size_y=_BAR[1]),
        geometry=[GeometrySpec('p', 'point', {'x': 0.5 * _BAR[0], 'y': 0.75 * _BAR[1]})],
        materials=[MaterialSpec('resin', properties={'youngs_modulus': youngs, 'poisson_ratio': poisson,
                                                     'alpha': alpha}, selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, 'nonlinear_solid',
                             settings={'geometry': 'axisymmetric', 'discretization': 'linear', 'tolerance': 1e-10,
                                       'max_iterations': 30, 'time_step': _BAR_STEP,
                                       'reference_temperature': _BAR_START, 'material_model': 'viscoelastic',
                                       **_BAR_LAW}, features=features)],
        meshes=[MeshSpec(name='mesh', kind=TRIANGLE_MESH, mode='uniform', dx=_BAR_CELL, mesher='builtin')],
        solver_defaults=cpu_defaults(), study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _BAR_TIME}))}


def _bar_reference(count) -> tuple:
    """(axial stress, degree of cure) after each of `count` steps."""
    law = _BAR_LAW
    youngs, poisson, alpha = (float32_value(value) for value in _BAR_MATERIAL)
    transition = law['glass_transition_temperature']
    times = np.array([math.inf] + [row[0] for row in law['relaxation_branches']])
    shears = np.array([youngs / (2.0 * (1.0 + poisson))] + [row[1] for row in law['relaxation_branches']])
    bulks = np.array([youngs / (3.0 * (1.0 - 2.0 * poisson))] + [row[2] for row in law['relaxation_branches']])

    def temperature(time):
        return _BAR_START - _BAR_COOLING * time / _BAR_TIME

    def speed(kelvin):   # 1 / a_T
        reference = law['shift_reference_temperature']
        if kelvin < reference:
            return math.exp(law['shift_q_over_r'] * (1.0 / reference - 1.0 / kelvin))
        return 10.0 ** (law['wlf_c1'] * (kelvin - reference) / (law['wlf_c2'] + kelvin - reference))

    def cure_rate(time, degree):
        first, second = (law[f'cure_rate_{index}'] * math.exp(-law[f'cure_q_over_r_{index}'] / temperature(time))
                         for index in (1, 2))
        return (first + second * degree ** law['cure_order_m']) * (1.0 - degree) ** law['cure_order_n']

    def share(degree):
        gel, uncured = law['gel_degree_of_cure'], law['uncured_modulus_fraction']
        return uncured + (1.0 - uncured) * (max(degree ** 2 - gel ** 2, 0.0) / (1.0 - gel ** 2)) ** (8.0 / 3.0)

    def free_strain(time, degree):
        kelvin = temperature(time)
        hot = max(kelvin - transition, 0.0) - (_BAR_START - transition)
        return (alpha * (kelvin - _BAR_START) + (law['expansion_above_transition'] - alpha) * hot
                - law['cure_shrinkage'] / 3.0 * (degree - law['initial_degree_of_cure']))

    degree, before = law['initial_degree_of_cure'], 0.0
    deviators, pressures = np.zeros(times.size), np.zeros(times.size)   # axial deviator, mean stress per branch
    stresses, degrees = [], []
    for index in range(count):
        start, fine = index * _BAR_STEP, _BAR_STEP / _BAR_SUBSTEPS
        shares = [share(degree)]
        for sub in range(_BAR_SUBSTEPS):
            time = start + sub * fine
            one = cure_rate(time, degree)
            two = cure_rate(time + 0.5 * fine, degree + 0.5 * fine * one)
            three = cure_rate(time + 0.5 * fine, degree + 0.5 * fine * two)
            four = cure_rate(time + fine, degree + fine * three)
            degree += fine / 6.0 * (one + 2.0 * two + 2.0 * three + four)
            shares.append(share(degree))
        grown = float(_simpson(np.array(shares), 1.0))
        reduced = float(_simpson(np.array([speed(temperature(start + _BAR_STEP * part))
                                           for part in np.linspace(0.0, 1.0, 401)]), _BAR_STEP))
        x = reduced / times
        decay = np.exp(-x)
        mean = np.array([1.0 if value == 0.0 else -math.expm1(-value) / value for value in x.tolist()])
        shear, bulk = grown * float(shears @ mean), float(bulks @ mean)
        after = -free_strain(start + _BAR_STEP, degree)
        axial, before = after - before, after
        left_deviator, left_pressure = float(deviators @ decay), float(pressures @ decay)
        radial = ((0.5 * left_deviator + 2.0 / 3.0 * shear * axial - left_pressure - bulk * axial)
                  / (2.0 / 3.0 * shear + 2.0 * bulk))
        deviators = decay * deviators + 4.0 / 3.0 * grown * shears * mean * (axial - radial)
        pressures = decay * pressures + bulks * mean * (axial + 2.0 * radial)
        stresses.append(float(deviators.sum() + pressures.sum()))
        degrees.append(degree)
    return np.array(stresses), np.array(degrees)


def _check_bar(results_by_name):
    results = results_by_name['bar']
    count = int(round(_BAR_TIME / _BAR_STEP))
    errors, details = {}, {}
    for name, expected in zip(('stress', 'cure'), _bar_reference(count)):
        measured = np.asarray(results.result(_PHYSICS, name)['values'], dtype=np.float64)
        errors[name] = _misfit(measured, expected) if measured.size == count else math.inf
        details[name] = {'measured': measured.tolist(), 'expected': expected.tolist()}
    return scaled_worst_result(errors, dict(_BAR_TOLERANCES), **details)


VISCOELASTIC_TIME_CASES = (
    SelfTestCase(
        name='nonlinear_solid_viscoelastic_law',
        label='Nonlinear solid: viscoelastic law at single points, temperature shift, cure',
        description=('No model run. Prony series with bulk branches: relaxation and constant-rate straining in coarse '
                     'steps with the dissipated energy against the closed forms, the stationary (relaxed) response, '
                     'the reduced time of a 70 K ramp in one step for the Arrhenius and the WLF / Arrhenius shift '
                     'against a fine quadrature, n-th order and autocatalytic cure in one step against the closed '
                     'forms, shrinkage at constant strain, stiffening that leaves the stress alone and meets the next '
                     'strain with the grown moduli, and the tangent against differences. Tolerances reasoned, not '
                     'calibrated. measured = error in tolerance units, tolerance 1.'),
        specs=no_runs, check=_check_law),
    SelfTestCase(
        name='nonlinear_solid_viscoelastic_bar',
        label='Nonlinear solid: viscoelastic bar that cures, shrinks and vitrifies between fixed ends',
        description=('An axisymmetric P1 bar held axially cools from 440 K to 340 K through its glass transition (WLF '
                     'above, Arrhenius below, two expansion coefficients) while it cures, stiffens and shrinks: axial '
                     'stress and degree of cure over time against a scalar integration with the same steps, '
                     'illustrative constants. Tolerances reasoned, not calibrated. measured = error in tolerance '
                     'units, tolerance 1.'),
        specs=_bar_specs, check=_check_bar),
)
