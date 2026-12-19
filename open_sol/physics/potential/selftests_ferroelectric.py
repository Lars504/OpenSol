"""Model-level self-tests of the ferroelectric hysteresis of electric_currents_transient (CPU, no run, a few material
points): the isotropic vector model (ferroelectric_vector.VectorElectricJilesAtherton) against the component-wise one
(ferroelectric.ElectricJilesAtherton) along a fixed axis and an oblique fixed direction (it reduces to the scalar
model), and in a slowly rotating field of constant magnitude (|P| settles to a constant, the component model's does
not); the numba twins of both models' sub-increments against their numpy forms. The FEM runs: selftests_transient.
Registered by definition_transient."""
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import NUMBA_MISSING_DETAILS, SubChecks, numba_twin_result
from .selftests_transient import _FERRO_MATERIAL, _FERRO_NAMES

# ---- currents_transient_ferroelectric_vector_model ----
_AXIS_EXACT = 1e-9                  # the same arithmetic up to the d x d feedback solve per sub-increment
_AXIS_FIELD, _AXIS_CYCLES, _AXIS_SAMPLES = 2e6, 1.0, 41   # V/m: E = amplitude sin(2 pi s) (1 + 0.3 s), s to 1
# fixed unit directions per component count (a row each): the x axis and an oblique one
_AXIS_DIRECTIONS = {2: ((1.0, 0.0), (0.6, 0.8)), 3: ((1.0, 0.0, 0.0), (1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0))}
_ROTATING_FIELD = 2e6               # V/m, |E| of the rotating field (after a ramp along x)
_ROTATING_STEPS, _ROTATING_TURNS = 48, 1.25   # chords per turn; turns: judged over the last quarter turn
_ROTATING_SPREAD = 1e-3             # (max - min) |P| / ferro_ps of the vector model there (the first turn's transient)
_COMPONENT_SPREAD = 1e-2            # the component model's spread must exceed this (period: a quarter turn)
# ---- currents_transient_ferroelectric_numba ----
_TWIN_TOLERANCE = 1e-9              # round-off of P over up to ~1000 sub-increments per leg
_TWIN_ROWS, _TWIN_FIELD = 16, 1e6   # material points per model, largest |E| [V/m] of a leg (= ferro_k)


def _parameters(rows=1):
    """The selftests_transient ferroelectric material's ferro_* values as (rows,) lists."""
    return [[float(_FERRO_MATERIAL[name])] * rows for name in _FERRO_NAMES]


def _check_vector_model(_):
    """The vector model along fixed unit directions u (rows of _AXIS_DIRECTIONS, 2 and 3 components) against the
    component model driven by e = E . u along x, at every evaluation of a path with two reversals: P = P_x u, dP / dE u
    = slope_x u (the last sub-increment's) and upper_slope u = upper_slope_x u (relative to the largest |P| / slope).
    Rotating field: E ramped to _ROTATING_FIELD along x, then turned at constant |E| by _ROTATING_STEPS chords per turn:
    the spread of |P| over the last quarter turn (after the first turn) / ferro_ps <= _ROTATING_SPREAD for the vector
    model, > _COMPONENT_SPREAD for the component model. And: an unknown model kind raises."""
    import math

    import numpy as np   # lazy: selftests import no numerics at module level
    from .ferroelectric import ElectricJilesAtherton, FerroelectricTerm
    from .ferroelectric_vector import VectorElectricJilesAtherton
    checks = SubChecks()
    path = np.linspace(0.0, _AXIS_CYCLES, _AXIS_SAMPLES)
    fields = _AXIS_FIELD * np.sin(2.0 * math.pi * path) * (1.0 + 0.3 * path)
    reference = ElectricJilesAtherton(*_parameters(), components=2, label='component reference')
    vectors = {components: (VectorElectricJilesAtherton(*_parameters(len(directions)), components=components,
                                                        label=f'vector model ({components} components)'),
                            np.array(directions)) for components, directions in _AXIS_DIRECTIONS.items()}
    reference_state = reference.virgin()
    states = {components: model.virgin() for components, (model, _) in vectors.items()}
    errors = {(components, name): np.zeros(len(directions)) for components, directions in _AXIS_DIRECTIONS.items()
              for name in ('P', 'slope', 'upper_slope')}
    scales = {'P': 0.0, 'slope': 0.0, 'upper_slope': 0.0}
    for value in fields[1:]:
        P_x, slope_x, reference_state = reference.evaluate(reference_state, np.array([[value, 0.0]]))
        upper_x = reference.upper_slope(reference_state)[0, 0]
        expected = {'P': P_x[0, 0], 'slope': slope_x[0, 0], 'upper_slope': upper_x}
        for name, number in expected.items():
            scales[name] = max(scales[name], abs(float(number)))
        for components, (model, directions) in vectors.items():
            P, slope, states[components] = model.evaluate(states[components], value * directions)
            measured = {'P': P, 'slope': np.einsum('rij,rj->ri', slope, directions),
                        'upper_slope': np.einsum('rij,rj->ri', model.upper_slope(states[components]), directions)}
            for name, values in measured.items():
                deviation = np.abs(values - expected[name] * directions).max(axis=1)
                np.maximum(errors[(components, name)], deviation, out=errors[(components, name)])
    for (components, name), deviation in errors.items():
        for row, label in enumerate(('x_axis', 'oblique')):
            checks.add_error(f'axis_{components}d_{label}_{name}', float(deviation[row]) / scales[name], _AXIS_EXACT)
    spreads = {}
    for kind, law in (('vector', VectorElectricJilesAtherton), ('component', ElectricJilesAtherton)):
        model = law(*_parameters(), components=2, label=f'{kind} model, rotating field')
        state = model.virgin()
        magnitudes = []
        steps = int(round(_ROTATING_STEPS * _ROTATING_TURNS))
        judged_from = steps - _ROTATING_STEPS // 4
        for step in range(steps + 1):
            angle = 2.0 * math.pi * step / _ROTATING_STEPS
            field = _ROTATING_FIELD * np.array([[math.cos(angle), math.sin(angle)]])
            P, _, state = model.evaluate(state, field)
            if step >= judged_from:
                magnitudes.append(float(np.hypot(P[0, 0], P[0, 1])))
        spreads[kind] = (max(magnitudes) - min(magnitudes)) / float(_FERRO_MATERIAL['ferro_ps'])
    checks.add_error('rotating_vector_abs_P_spread', spreads['vector'], _ROTATING_SPREAD)
    checks.add_bound('rotating_component_abs_P_spread', spreads['component'], _COMPONENT_SPREAD, at_least=True)
    checks.add_raises('unknown_model_raises',
                      lambda: FerroelectricTerm(None, 2, False, [], [], 'selftest term', model='isotropic'))
    return checks.result(spreads=spreads)


def _check_numba(_):
    """numba vs numpy sub-increment twins of both models (2 and 3 components, _TWIN_ROWS points with the material's
    parameters each scaled by 0.95 - 1.05) leg by leg along random paths: first poling, half of the points at rest, a
    turn, a reversal; error = the worst max |numba - numpy| relative to the peak of each output."""
    from ...core.kernels import numba_available
    if not numba_available():
        return {'measured': 0.0, 'expected': 0.0, 'error': 0.0, 'tolerance': _TWIN_TOLERANCE,
                'details': dict(NUMBA_MISSING_DETAILS)}
    import numba
    import numpy as np   # lazy: selftests import no numerics at module level
    from . import ferroelectric, ferroelectric_vector
    rng = np.random.default_rng(20261219)
    comparisons = {}
    for components in (2, 3):
        parameters = [np.array(values) * rng.uniform(0.95, 1.05, _TWIN_ROWS) for values in _parameters(_TWIN_ROWS)]
        first, turned = (rng.standard_normal((_TWIN_ROWS, components)) for _ in range(2))
        first *= _TWIN_FIELD * rng.uniform(0.5, 1.0, (_TWIN_ROWS, 1)) / np.linalg.norm(first, axis=1)[:, None]
        turned *= _TWIN_FIELD * rng.uniform(0.5, 1.0, (_TWIN_ROWS, 1)) / np.linalg.norm(turned, axis=1)[:, None]
        resting = np.where(np.arange(_TWIN_ROWS)[:, None] % 2 == 0, first, turned)
        for module, law in ((ferroelectric, ferroelectric.ElectricJilesAtherton),
                            (ferroelectric_vector, ferroelectric_vector.VectorElectricJilesAtherton)):
            model = law(*parameters, components=components, label=f'{law.kind} twin model')
            twins = (module._integrate_host, module._integrate_numba(numba))
            state = model.virgin()
            for leg, field in (('first poling', first), ('half at rest', resting), ('turn', turned),
                               ('reversal', -turned)):
                arguments, _ = model._path_arguments(state, field)
                comparisons[f'{law.kind}, {components} components, {leg}'] = (*twins, arguments)
                state = model.evaluate(state, field)[2]
    return numba_twin_result(comparisons, {}, _TWIN_TOLERANCE, numba)


FERROELECTRIC_MODEL_SELFTEST_CASES = (
    SelfTestCase(
        name='currents_transient_ferroelectric_vector_model',
        label='Electric currents in time: vector ferroelectric hysteresis along an axis and in a rotating field',
        description=(
            'CPU, no run: ferroelectric_vector.VectorElectricJilesAtherton (ferroelectric_model vector) with the '
            f'parameters {_FERRO_MATERIAL} driven along fixed unit directions (x and (0.6, 0.8) in 2D, x and (1, 2, 2) '
            '/ 3 in 3D) against ferroelectric.ElectricJilesAtherton (the component model) driven by E . u along x, '
            f'{_AXIS_SAMPLES - 1} evaluations of E = {_AXIS_FIELD:g} sin(2 pi s) (1 + 0.3 s) V/m, s to '
            f'{_AXIS_CYCLES:g} (virgin curve, two reversals): P = P_x u, dP / dE u = slope_x u and the upper slope '
            f'likewise (tolerance {_AXIS_EXACT:g} of the largest value: the same arithmetic). A field of '
            f'{_ROTATING_FIELD:g} V/m (ramped along x) rotating by {_ROTATING_STEPS} chords per turn for '
            f'{_ROTATING_TURNS:g} turns: over the last quarter turn the vector model\'s |P| spread / ferro_ps <= '
            f'{_ROTATING_SPREAD:g} (rotational invariance; the first turn\'s transient decays), the component '
            f"model's >= {_COMPONENT_SPREAD:g}. An unknown ferroelectric_model raises."),
        specs=lambda: {}, check=_check_vector_model, backends=('cpu',)),
    SelfTestCase(
        name='currents_transient_ferroelectric_numba',
        label='Electric currents in time: numba vs numpy ferroelectric Jiles-Atherton sub-increments (CPU)',
        description=(
            'The numba twins of the ferroelectric sub-increment loops (ferroelectric._integrate_numba, '
            'ferroelectric_vector._integrate_numba) against their numpy forms: '
            f'{_TWIN_ROWS} material points ({_FERRO_MATERIAL}, each ferro_* scaled by 0.95 - 1.05) with 2 and 3 '
            f'components along random paths up to {_TWIN_FIELD:g} V/m (first poling, half of the points at rest, a '
            'turn, a reversal): P, Pirr and the last dP / dE of every leg from the same start state; measured = error '
            f'= the worst max |numba - numpy| relative to the peak of each output, tolerance {_TWIN_TOLERANCE:g}. '
            'Without numba nothing is compared (error 0).'),
        specs=lambda: {}, check=_check_numba, backends=('cpu',)),
)
