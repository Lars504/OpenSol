"""Self-tests of the Anand and Chaboche laws of the nonlinear solids (inelastic_laws.py; definition_nonlinear_solid
registers them): the laws alone, called at a few points in simple shear or at random strains (steady state, relaxation,
hardening curves, tangents, very long creep steps, the published constants), and an axisymmetric bar of a few P1
elements under each law with a changing temperature against a scalar integration written independently here."""
import math

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...model.schema import TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import cpu_defaults, float32_value, no_runs, scaled_worst_result
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)

_PHYSICS = 'structure'
_ANAND_RECORD = 'sac305_anand'   # the inelastic_data record both cases run


def _anand_constants() -> dict:
    from .inelastic_data import INELASTIC_DATA
    return dict(INELASTIC_DATA[_ANAND_RECORD].constants)


# ---- nonlinear_solid_inelastic_laws: constitutive.evaluate alone. Simple shear F = 1 + gamma e_x (x) e_y with e =
# gamma / sqrt(3) makes every law scalar: q = 3 G (e - p) along the direction s = +-1, p the signed equivalent
# inelastic strain.
# 'steady': Anand at a constant rate r and temperature settles at s* = s_hat Z^n, q = s* / xi asinh(Z^m), Z = r / A
# exp(Q/R / T); for a = 1.5 B = 1 - s / s* falls as (2 s* / (h0 p))^2 with the inelastic strain p: ~1e-7 at p = 50.
# 'relaxation': a pull at 1e-3 1/s to e = 0.01, then a hold: dq/dt = 3 G (de/dt - r), ds/dt = h0 |B|^a sign(B) r by
# RK4 here, by backward Euler with N and 2 N steps there, extrapolated (2 x_2N - x_N). In the hold t = duration (k /
# N)^3: the rate falls over decades.
# 'hardening': prescribed plastic increments +-d (K forward, 2 K back, 2 K forward). Voce: R = H p + Q (1 - exp(-b p))
# of the accumulated p, one point with Q > 0, one with Q < 0. Backward Euler of dX = C dp_s - gamma X dp over n equal
# increments from X0 along s: X = s C / gamma + (X0 - s C / gamma) (1 + gamma d)^-n (-> exp(-gamma p)), gamma = 0: X0 +
# C n d s. The strain that gives such a step is e = p_s + (sum X + s (sigma_y + R)) / 3 G, and the law must return q s =
# sum X + s (sigma_y + R).
# 'tangent': random strains after a random first step against central differences; chaboche: against their symmetric
# part (its tangent is symmetrised by design).
# 'long creep step': q_trial / sigma_ref ~ 1e4 (sinh overflows) and a Norton exponent of 15: q must be the stress whose
# rate is d / dt.
_LAW_MODULI = (50e9, 0.35)                     # E [Pa], nu
_STEADY_RATES = (1e-4, 1e-3, 1e-2)             # [1/s]
_STEADY_TEMPERATURES = (248.15, 298.15, 398.15)
_STEADY_INCREMENT, _STEADY_STEPS = 1.0, 50     # equivalent strain per step
_PULL_RATE, _PULL_TIME, _HOLD_TIME = 1e-3, 10.0, 100.0
_RELAX_STEPS, _RELAX_REFERENCE_STEPS = 100, 2000
_CYCLE_INCREMENT, _CYCLE_LENGTH = 1e-3, 5
_CYCLE_KINEMATIC = ((40e9, 800.0), (10e9, 100.0), (1e9, 0.0))   # C_i [Pa], gamma_i
_CYCLE_ISOTROPIC = {'yield_stress': 100e6, 'isotropic_hardening': 0.5e9, 'voce_rate': 50.0}
_CYCLE_VOCE = (60e6, -40e6)
_DIFFERENCE_STEP = 3e-8                        # strain; the shortest scale of the laws here is ~5e-5
_LAW_TOLERANCES = {'steady': 1e-6, 'relaxation': 3e-3, 'hardening': 1e-8, 'work': 1e-8, 'tangent': 1e-5,
                   'long creep step': 1e-8}


def _shear_modulus() -> float:
    return _LAW_MODULI[0] / (2.0 * (1.0 + _LAW_MODULI[1]))


def _parameters(constants):
    from . import constitutive
    return constitutive.Parameters(youngs_modulus=_LAW_MODULI[0], poisson_ratio=_LAW_MODULI[1], **constants)


def _sheared(strains):
    """F rows (full layout) of simple shear with the equivalent strains e (N,)."""
    from . import constitutive
    rows = constitutive.identity(constitutive.FULL, len(strains))
    rows[:, 1] = math.sqrt(3.0) * np.asarray(strains)
    return rows


def _signed_stress(cauchy) -> np.ndarray:
    return math.sqrt(3.0) * cauchy[:, 0, 1]


def _steady_error(constants) -> float:
    from . import constitutive
    temperatures = np.array(_STEADY_TEMPERATURES)
    parameters = _parameters(constants)
    worst = 0.0
    for rate in _STEADY_RATES:
        history = constitutive.initial_history('anand', temperatures.size)
        step = constitutive.LawStep(_STEADY_INCREMENT / rate, temperatures, temperatures)
        for index in range(1, _STEADY_STEPS + 1):
            strain = np.full(temperatures.size, _STEADY_INCREMENT * index)
            _, _, history, cauchy = constitutive.evaluate('anand', _sheared(strain), parameters, history, step)
        factor = rate / constants['anand_rate'] * np.exp(constants['anand_q_over_r'] / temperatures)
        resistance = constants['anand_s_hat'] * factor ** constants['anand_n']
        stress = resistance / constants['anand_xi'] * np.arcsinh(factor ** constants['anand_m'])
        kept = constants['anand_s0'] + history['resistance_change']
        worst = max(worst, float(np.abs(_signed_stress(cauchy) / stress - 1.0).max()),
                    float(np.abs(kept / resistance - 1.0).max()))
    return worst


def _hold_times(steps) -> np.ndarray:
    return _HOLD_TIME * (np.arange(steps + 1) / steps) ** 3


def _relaxation_by_law(constants, temperatures, steps) -> np.ndarray:
    """Rows (q, s) at the end of the pull and of the hold, (4, points)."""
    from . import constitutive
    parameters = _parameters(constants)
    history = constitutive.initial_history('anand', temperatures.size)
    rows = []
    for times, rate in ((np.linspace(0.0, _PULL_TIME, steps + 1), _PULL_RATE), (_hold_times(steps), 0.0)):
        start = 0.0 if rate else _PULL_RATE * _PULL_TIME
        for before, now in zip(times[:-1], times[1:]):
            strain = np.full(temperatures.size, start + rate * now)
            _, _, history, cauchy = constitutive.evaluate(
                'anand', _sheared(strain), parameters, history,
                constitutive.LawStep(float(now - before), temperatures, temperatures))
        rows += [_signed_stress(cauchy), constants['anand_s0'] + history['resistance_change']]
    return np.array(rows)


def _relaxation_by_rk4(constants, temperatures) -> np.ndarray:
    """The rows of _relaxation_by_law from the rate equations."""
    stiffness = 3.0 * _shear_modulus()
    speed = constants['anand_rate'] * np.exp(-constants['anand_q_over_r'] / temperatures)

    def slopes(state, strain_rate):
        stress, resistance = state
        flow = speed * np.sinh(constants['anand_xi'] * stress / resistance) ** (1.0 / constants['anand_m'])
        saturation = constants['anand_s_hat'] * (np.maximum(flow, 1e-300) / speed) ** constants['anand_n']
        distance = 1.0 - resistance / saturation
        hardening = constants['anand_h0'] * np.abs(distance) ** constants['anand_a'] * np.sign(distance)
        return np.array([stiffness * (strain_rate - flow), hardening * flow])

    state = np.array([np.zeros(temperatures.size), np.full(temperatures.size, constants['anand_s0'])])
    rows = []
    for times, rate in ((np.linspace(0.0, _PULL_TIME, _RELAX_REFERENCE_STEPS + 1), _PULL_RATE),
                        (_hold_times(_RELAX_REFERENCE_STEPS), 0.0)):
        for step in np.diff(times):
            first = slopes(state, rate)
            second = slopes(state + 0.5 * step * first, rate)
            third = slopes(state + 0.5 * step * second, rate)
            fourth = slopes(state + step * third, rate)
            state = state + step / 6.0 * (first + 2.0 * second + 2.0 * third + fourth)
        rows += [state[0], state[1]]
    return np.array(rows)


def _hardening_errors() -> tuple:
    """(stress, work) errors of the prescribed plastic cycle over the largest stress / work."""
    from . import constitutive
    voce = np.array(_CYCLE_VOCE)
    constants = {**_CYCLE_ISOTROPIC, 'voce_stress': voce}
    for index, (modulus, recovery) in enumerate(_CYCLE_KINEMATIC, start=1):
        constants.update({f'kinematic_modulus_{index}': modulus, f'kinematic_recovery_{index}': recovery})
    parameters = _parameters(constants)
    history = constitutive.initial_history('chaboche_plasticity', voce.size)
    yield_stress, linear, rate = (_CYCLE_ISOTROPIC[name]
                                  for name in ('yield_stress', 'isotropic_hardening', 'voce_rate'))
    increment, plastic, accumulated = _CYCLE_INCREMENT, 0.0, 0.0
    starts = [0.0] * len(_CYCLE_KINEMATIC)
    back_before, back_work = 0.0, 0.0
    stress_error = work_error = stress_scale = work_scale = 0.0
    for sign, count in ((1.0, _CYCLE_LENGTH), (-1.0, 2 * _CYCLE_LENGTH), (1.0, 2 * _CYCLE_LENGTH)):
        for step in range(1, count + 1):
            plastic += sign * increment
            accumulated += increment
            backs = [start + sign * modulus * step * increment if recovery == 0.0 else sign * modulus / recovery
                     + (start - sign * modulus / recovery) * (1.0 + recovery * increment) ** -step
                     for start, (modulus, recovery) in zip(starts, _CYCLE_KINEMATIC)]
            radius = yield_stress + linear * accumulated + voce * (1.0 - math.exp(-rate * accumulated))
            expected = sum(backs) + sign * radius
            strain = plastic + expected / (3.0 * _shear_modulus())
            _, _, history, cauchy = constitutive.evaluate('chaboche_plasticity', _sheared(strain), parameters,
                                                          history, 0.0)
            back_work += 0.5 * (back_before + sum(backs)) * sign * increment   # linear X over a step, as the law
            back_before = sum(backs)
            work = back_work + yield_stress * accumulated + 0.5 * linear * accumulated ** 2 + voce * (
                accumulated + math.expm1(-rate * accumulated) / rate)
            stress_error = max(stress_error, float(np.abs(_signed_stress(cauchy) - expected).max()))
            work_error = max(work_error, float(np.abs(history['inelastic_work'] - work).max()))
            stress_scale = max(stress_scale, float(np.abs(expected).max()))
            work_scale = max(work_scale, float(np.abs(work).max()))
        starts = backs
    return stress_error / stress_scale, work_error / work_scale


def _tangent_errors(constants) -> dict:
    """{'<model> <columns of F>': (tangent error, largest unsymmetric part of the differences), both over the largest
    modulus}."""
    from . import constitutive
    rng = np.random.default_rng(2027)
    count = 6
    temperatures = np.linspace(260.0, 400.0, count)
    chaboche = {**_CYCLE_ISOTROPIC, 'voce_stress': _CYCLE_VOCE[0]}
    for index, (modulus, recovery) in enumerate(_CYCLE_KINEMATIC, start=1):
        chaboche.update({f'kinematic_modulus_{index}': modulus, f'kinematic_recovery_{index}': recovery})
    errors = {}
    for model, values in (('anand', constants), ('chaboche_plasticity', chaboche)):
        parameters = _parameters(values)
        step = constitutive.LawStep(1.0, temperatures, temperatures)
        for size in (constitutive.REDUCED, constitutive.FULL):
            first = constitutive.identity(size, count) + 0.01 * rng.uniform(-1.0, 1.0, (count, size))
            history = constitutive.evaluate(model, first, parameters, constitutive.initial_history(model, count),
                                            step)[2]
            second = first + 0.01 * rng.uniform(-1.0, 1.0, (count, size))
            moduli = constitutive.evaluate(model, second, parameters, history, step)[1]
            difference = np.empty_like(moduli)
            for column in range(size):
                shift = np.zeros(size)
                shift[column] = _DIFFERENCE_STEP
                forward, backward = (constitutive.evaluate(model, second + sign * shift, parameters, history, step)[0]
                                     for sign in (1.0, -1.0))
                difference[:, :, column] = (forward - backward) / (2.0 * _DIFFERENCE_STEP)
            swapped = np.swapaxes(difference, 1, 2)
            scale = float(np.abs(moduli).max())
            expected = difference if model == 'anand' else 0.5 * (difference + swapped)
            errors[f'{model} {size}'] = (float(np.abs(moduli - expected).max()) / scale,
                                         float(np.abs(difference - swapped).max()) / scale)
    return errors


def _long_creep_error() -> float:
    from . import constitutive
    strain, time_step = np.array([1.0, 3.0]), 1.0
    stiffness = 3.0 * _shear_modulus()
    worst = 0.0
    for model, constants in (('garofalo_creep', {'creep_coefficient': 1e-6, 'creep_exponent': 5.0,
                                                 'creep_reference_stress': 5e6}),
                             ('norton_creep', {'creep_coefficient': 1e-120, 'creep_exponent': 15.0})):
        history = constitutive.initial_history(model, strain.size)
        _, _, trial, cauchy = constitutive.evaluate(model, _sheared(strain), _parameters(constants), history,
                                                    time_step)
        increment = trial['equivalent_creep_strain']
        base = (increment / (time_step * constants['creep_coefficient'])) ** (1.0 / constants['creep_exponent'])
        stress = base if model == 'norton_creep' else constants['creep_reference_stress'] * np.arcsinh(base)
        worst = max(worst, float(np.abs(_signed_stress(cauchy) / stress - 1.0).max()),
                    float(np.abs(increment + stress / stiffness - strain).max()))
    return worst


def _preset_problems() -> list:
    """Records of inelastic_data whose constants the law or the Params refuse."""
    from . import constitutive
    from .definition_material_laws import resolved_law
    from .inelastic_data import INELASTIC_DATA

    def refuse(message, consequence):
        raise ValueError(message)

    problems = []
    for name, record in INELASTIC_DATA.items():
        try:
            model, values = resolved_law({'material_model': 'library', 'library_law': name})
            read = set(constitutive.LAWS[model].constants) | set(constitutive.LAWS[model].factors.values())
            unread = set(record.constants) - read
            if unread:
                raise ValueError(f"{', '.join(sorted(unread))} not read by {model}")
            constitutive.checked_constants(model, values, refuse)
        except ValueError as error:
            problems.append(f'{name}: {error}')
    return problems


def _check_laws(results_by_name):
    constants = _anand_constants()
    temperatures = np.array(_STEADY_TEMPERATURES)
    coarse, fine = (_relaxation_by_law(constants, temperatures, steps) for steps in (_RELAX_STEPS, 2 * _RELAX_STEPS))
    reference = _relaxation_by_rk4(constants, temperatures)
    stress_error, work_error = _hardening_errors()
    tangents = _tangent_errors(constants)
    errors = {'steady': _steady_error(constants),
              'relaxation': float(np.abs((2.0 * fine - coarse) / reference - 1.0).max()),
              'hardening': stress_error, 'work': work_error,
              'tangent': max(error for error, _ in tangents.values()), 'long creep step': _long_creep_error()}
    problems = _preset_problems()
    tolerances = dict(_LAW_TOLERANCES)
    if problems:
        errors['presets'], tolerances['presets'] = math.inf, 1.0
    return scaled_worst_result(errors, tolerances, preset_problems=problems, tangents=tangents,
                               one_level_relaxation_error=float(np.abs(fine / reference - 1.0).max()),
                               relaxation_reference=reference.tolist())


# ---- nonlinear_solid_inelastic_bar: an axisymmetric bar (radius 1 mm, length 2 mm, P1) between rollers, its end pulled
# by u_y(t) while the temperature changes, free sideways: uniaxial stress sigma = E (eps - alpha dT - eps_p). 'anand':
# the library constants of _ANAND_RECORD, pulled to 1 % in 10 s and held, warming by 60 K. 'chaboche': +-1 % triangles
# with two back stresses and a Voce part, yield stress and hardening falling with temperature. Reference: backward Euler
# with the steps of the model, each step's inelastic increment by bisection (Chaboche: the back strain a of X = C(T) a
# obeys da = d eps_p - gamma a dp).
_BAR = (1e-3, 2e-3)
_BAR_CELL = 0.5e-3
_BAR_MATERIAL = (50e9, 0.35, 22e-6)            # E [Pa], nu, alpha [1/K]
_BAR_REFERENCE_TEMPERATURE = 293.15            # = the default reference_temperature
_BAR_STRAIN = 0.01
_BAR_RISE = 60.0
_BAR_TOLERANCE = 5e-6                          # Newton at 1e-11, float32 material arrays and samples
_BAR_CHABOCHE = {'yield_stress': 100e6, 'isotropic_hardening': 0.2e9, 'voce_stress': 40e6, 'voce_rate': 30.0,
                 'kinematic_modulus_1': 20e9, 'kinematic_recovery_1': 300.0, 'kinematic_modulus_2': 2e9,
                 'kinematic_recovery_2': 0.0}
_BAR_YIELD_FACTOR, _BAR_HARDENING_FACTOR = 1e-3, 2e-3   # [1/K]: factor = 1 - c (T - T_reference)
# run -> (settings, time step, duration, pull over _BAR_STRAIN as an expression of t, the same as a function)
_BAR_RUNS = {
    'anand': ({'material_model': 'library', 'library_law': _ANAND_RECORD}, 1.0, 16.0, 'min(t/10, 1)',
              lambda t: min(t / 10.0, 1.0)),
    'chaboche': ({'material_model': 'chaboche_plasticity', **_BAR_CHABOCHE,
                  'yield_stress_factor': f'1 - {_BAR_YIELD_FACTOR!r}*(T - {_BAR_REFERENCE_TEMPERATURE!r})',
                  'hardening_factor': f'1 - {_BAR_HARDENING_FACTOR!r}*(T - {_BAR_REFERENCE_TEMPERATURE!r})'},
                 0.25, 4.0, 'min(t, max(2 - t, t - 4))', lambda t: min(t, max(2.0 - t, t - 4.0)))}


def _bar_spec(run):
    settings, time_step, duration, pull, _ = _BAR_RUNS[run]
    features = [FeatureSpec('base', 'roller', ['y_lo']),
                FeatureSpec('pull', 'displacement', ['y_hi'],
                            {'u_x': None, 'u_y': f'{_BAR_STRAIN * _BAR[1]!r}*({pull})'}),
                FeatureSpec('warming', 'temperature_change', ['all'],
                            {'delta_T': _BAR_RISE, 'time_factor': f't/{duration!r}'}),
                FeatureSpec('stress', 'solid_probe', ['p'], {'component': 'stress_yy'}),
                FeatureSpec('strain', 'solid_probe', ['p'], {'component': 'equivalent_inelastic_strain'}),
                FeatureSpec('work', 'solid_average', ['all'], {'component': 'inelastic_work_density'})]
    youngs, poisson, alpha = _BAR_MATERIAL
    return ModelSpec(
        title=f'Self-test: nonlinear solid, {run} bar with a changing temperature',
        domain=DomainSpec(size_x=_BAR[0], size_y=_BAR[1]),
        geometry=[GeometrySpec('p', 'point', {'x': 0.5 * _BAR[0], 'y': 0.75 * _BAR[1]})],
        materials=[MaterialSpec('metal', properties={'youngs_modulus': youngs, 'poisson_ratio': poisson,
                                                     'alpha': alpha}, selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, 'nonlinear_solid',
                             settings={'geometry': 'axisymmetric', 'discretization': 'linear', 'tolerance': 1e-11,
                                       'max_iterations': 30, 'time_step': time_step, **settings},
                             features=features)],
        meshes=[MeshSpec(name='mesh', kind=TRIANGLE_MESH, mode='uniform', dx=_BAR_CELL, mesher='builtin')],
        solver_defaults=cpu_defaults(), study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': duration}))


def _bar_specs():
    return {run: _bar_spec(run) for run in _BAR_RUNS}


def _bisect(grows, low, high) -> float:
    """Boundary in [low, high] between grows(x) True (left) and False (right)."""
    for _ in range(200):
        middle = 0.5 * (low + high)
        if middle in (low, high):
            break
        low, high = (middle, high) if grows(middle) else (low, middle)
    return 0.5 * (low + high)


def _anand_bar(strains, temperatures, time_step, youngs) -> list:
    """Rows (stress, accumulated strain, work density) at mechanical strains."""
    constants = _anand_constants()
    s_0, q_r, speed, xi, m, h_0, s_hat, n, a = (constants[f'anand_{name}'] for name in (
        's0', 'q_over_r', 'rate', 'xi', 'm', 'h0', 's_hat', 'n', 'a'))
    resistance, plastic, accumulated, work, rows = s_0, 0.0, 0.0, 0.0, []
    for strain, temperature in zip(strains, temperatures):
        trial = youngs * (strain - plastic)
        size = abs(trial)

        def resisting(step, temperature=temperature, start=resistance):
            """(s, q) at the end of a step with the inelastic increment `step`."""
            factor = step / time_step / speed * math.exp(q_r / temperature)
            saturation = s_hat * factor ** n
            level = _bisect(lambda s: s < start + h_0 * step * abs(1.0 - s / saturation) ** a
                            * math.copysign(1.0, 1.0 - s / saturation), min(start, saturation), max(start, saturation))
            return level, level / xi * math.asinh(factor ** m)

        logarithm = _bisect(lambda value: size - youngs * math.exp(value) > resisting(math.exp(value))[1],
                            math.log(size / youngs) - 100.0, math.log(size / youngs))
        step = math.exp(logarithm)
        resistance = resisting(step)[0]
        plastic += math.copysign(step, trial)
        accumulated += step
        work += (size - youngs * step) * step
        rows.append((youngs * (strain - plastic), accumulated, work))
    return rows


def _chaboche_bar(strains, temperatures, time_step, youngs) -> list:
    """Rows as _anand_bar."""
    values = _BAR_CHABOCHE
    terms = [(values[f'kinematic_modulus_{index}'], values[f'kinematic_recovery_{index}']) for index in (1, 2)]
    backs, plastic, accumulated, work, rows = [0.0, 0.0], 0.0, 0.0, 0.0, []
    for strain, temperature in zip(strains, temperatures):
        rise = temperature - _BAR_REFERENCE_TEMPERATURE
        yield_stress = values['yield_stress'] * (1.0 - _BAR_YIELD_FACTOR * rise)
        factor = 1.0 - _BAR_HARDENING_FACTOR * rise
        linear, voce, rate = (values['isotropic_hardening'] * factor, values['voce_stress'] * factor,
                              values['voce_rate'])
        relative = youngs * (strain - plastic) - sum(factor * modulus * back
                                                     for (modulus, _), back in zip(terms, backs))
        sign = math.copysign(1.0, relative)

        def moved(step, sign=sign, backs=tuple(backs)):
            return [(back + sign * step) / (1.0 + recovery * step) for (_, recovery), back in zip(terms, backs)]

        def beyond(step, sign=sign, factor=factor, plastic=plastic, start=accumulated, yield_stress=yield_stress,
                   linear=linear, voce=voce, strain=strain):
            shift = sum(factor * modulus * back for (modulus, _), back in zip(terms, moved(step)))
            stress = youngs * (strain - plastic - sign * step)
            return sign * (stress - shift) > (yield_stress + linear * (start + step)
                                              + voce * (1.0 - math.exp(-rate * (start + step))))

        step = _bisect(beyond, 0.0, abs(relative) / youngs) if beyond(0.0) else 0.0
        after = moved(step)
        work += ((yield_stress + voce + linear * (accumulated + 0.5 * step)) * step
                 + voce / rate * (math.exp(-rate * (accumulated + step)) - math.exp(-rate * accumulated))
                 + sum(0.5 * factor * modulus * (old + new) for (modulus, _), old, new in zip(terms, backs, after))
                 * sign * step)
        backs = after
        plastic += sign * step
        accumulated += step
        rows.append((youngs * (strain - plastic), accumulated, work))
    return rows


def _check_bar(results_by_name):
    youngs, alpha = float32_value(_BAR_MATERIAL[0]), float32_value(_BAR_MATERIAL[2])
    errors, details = {}, {}
    for run, results in results_by_name.items():
        _, time_step, duration, _, pull = _BAR_RUNS[run]
        series = {name: results.result(_PHYSICS, name) for name in ('stress', 'strain', 'work')}
        times = np.asarray(series['stress']['t'], dtype=np.float64)
        if times.size != int(round(duration / time_step)):
            errors[f'{run} samples'] = math.inf
            continue
        rise = _BAR_RISE * times / duration
        strains = _BAR_STRAIN * np.array([pull(time) for time in times.tolist()]) - alpha * rise
        integrate = _anand_bar if run == 'anand' else _chaboche_bar
        expected = np.array(integrate(strains.tolist(), (_BAR_REFERENCE_TEMPERATURE + rise).tolist(), time_step,
                                      youngs))
        for column, name in enumerate(series):
            measured = np.asarray(series[name]['values'], dtype=np.float64)
            scale = float(np.abs(expected[:, column]).max())
            errors[f'{run} {name}'] = float(np.abs(measured - expected[:, column]).max()) / scale
        details[run] = {'times': times.tolist(), 'expected_stress': expected[:, 0].tolist(),
                        'measured_stress': np.asarray(series['stress']['values'], dtype=np.float64).tolist()}
    return scaled_worst_result(errors, dict.fromkeys(errors, _BAR_TOLERANCE), **details)


INELASTIC_LAW_CASES = (
    SelfTestCase(
        name='nonlinear_solid_inelastic_laws',
        label='Nonlinear solid: Anand and Chaboche laws at single points, tangents, published constants',
        description=('No model run. Anand: steady stress and deformation resistance at nine rates / temperatures '
                     'against the closed form, a pull and hold against a Runge-Kutta integration of the rate equations '
                     '(extrapolated from two step sizes). Chaboche: Voce hardening and three Armstrong-Frederick back '
                     'stresses through a plastic cycle and its work against the closed form of the recurrence. Both '
                     'tangents against central differences (Chaboche: their symmetric part), creep steps far beyond '
                     'the stress scale of the law, and every published set of constants accepted by its law. '
                     'Tolerances reasoned, not calibrated. measured = error in tolerance units, tolerance 1.'),
        specs=no_runs, check=_check_laws),
    SelfTestCase(
        name='nonlinear_solid_inelastic_bar',
        label='Nonlinear solid: bar with Anand and Chaboche laws at changing temperature',
        description=('An axisymmetric P1 bar, warming by 60 K: pulled to 1 % and held with the published Anand '
                     'constants of SAC305, and cycled between +-1 % with Voce and Armstrong-Frederick hardening whose '
                     'constants fall with temperature; axial stress, accumulated inelastic strain and work density '
                     f'against a scalar integration with the same steps, within {_BAR_TOLERANCE:g} of their largest '
                     'value (reasoned, not calibrated). measured = error in tolerance units, tolerance 1.'),
        specs=_bar_specs, check=_check_bar),
)
