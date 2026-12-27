"""Self-test check of core.spectral_gap (CPU, no model run): a two-band family with a closed-form gap and optimum, the
soft gradient at a degeneracy, corrections and the projection on the feasible set; the SelfTestCase that runs it lives
in model.selftests_analytic, which passes its SubChecks.add (core imports no model)."""
# Two bands at two Bloch vectors: H_k = c + (v_k + z) . sigma (Pauli matrices, z in R^3) has the levels
# c -+ |v_k + z|, so the relative gap is 2 min_k |v_k + z| / c. The model gets it in the eigenbasis of H_k(0), where the
# derivatives are complex. With v_k = (p, +-s, h) and m = (p, 0, h), min_k |v_k + z|^2 <= mean_k |v_k + z|^2
# = s^2 + |m|^2 + 2 m . z + |z|^2, with equality for z_y = 0. Hence the optimum, for p < h and radius r:
#     ball alone:                        z = r m / |m|,                 min |v + z|^2 = s^2 + (|m| + r)^2
#     and z_z <= b < r h / |m|:          z = (sqrt(r^2 - b^2), 0, b),   s^2 + |m|^2 + r^2 + 2 (p z_x + h b)
#     and z_x + z_z = 0:                 z = (-r, 0, r) / sqrt 2,       s^2 + |m|^2 + r^2 + sqrt 2 r (h - p)
#     and both, b < r / sqrt 2, r < 2 s: z = (-b, 0, b),                s^2 + |m|^2 + 2 b^2 + 2 b (h - p)
# (last line: |z_y| > 0 gains z_y^2 but loses 2 s |z_y| at one of the two vectors).
import math

import numpy as np

_CENTRE, _P, _S, _H = 4.0, 0.3, 0.4, 0.5     # c, p, s, h
_RADIUS, _BOUND = 0.2, 0.1                   # r, b
_POINT_TOLERANCE = 1e-6      # gap at a given z: the derivatives are stored in single precision
# The final soft gap is found to about 1e-8 (single precision derivatives). It falls by z_y^2 / temperature (4e-4 here)
# off the optimum and the hard gap by z_y: sqrt(1e-8 x 4e-4) = 2e-6 of the levels, and a margin
_OPTIMUM_TOLERANCE = 3e-5
# Difference step 1e-4 against levels that vary over the temperature 0.07: (1e-4 / 0.07)^2 = 2e-6, and a margin
_DIFFERENCE_STEP, _GRADIENT_TOLERANCE = 1e-4, 2e-5
_GRADIENT_TEMPERATURE = 0.05


def _pauli_model():
    """The SpectralGapModel of the family above."""
    from .spectral_gap import SpectralGapModel
    pauli = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=np.complex128)
    offsets = np.array([[_P, _S, _H], [_P, -_S, _H]])
    levels, vectors = np.linalg.eigh(_CENTRE * np.eye(2) + np.einsum('kd,dij->kij', offsets, pauli))
    derivatives = np.einsum('kai,dab,kbj->kijd', vectors.conj(), pauli, vectors)
    return SpectralGapModel(levels, derivatives, 1), offsets


def _check_closed_form(add):
    model, offsets = _pauli_model()

    def exact_gap(z):
        return 2.0 * float(np.linalg.norm(offsets + z, axis=1).min()) / _CENTRE

    z = np.array([0.05, -0.11, 0.07])
    error = abs(model.gap(z) - exact_gap(z)) / exact_gap(z)
    add('gap_closed_form', error <= _POINT_TOLERANCE, error=error)
    temperature = 0.02     # x c = 0.08: the size of the difference of the two |v_k + z|, so both count
    value, _ = model.soft_gap(z, temperature)
    # two levels in each group: each edge moves by at most T log 2, the gap by twice that over c
    add('soft_gap_below_gap', 0.0 < exact_gap(z) - value < 2.0 * temperature * math.log(2.0), value=value)

    m_square, r, b = _P ** 2 + _H ** 2, _RADIUS, _BOUND
    upper = np.array([np.inf, np.inf, b])
    mean = np.array([1.0, 0.0, 1.0])
    cases = {
        'ball': ({}, _S ** 2 + (math.sqrt(m_square) + r) ** 2),
        'ball_box': ({'upper': upper},
                     _S ** 2 + m_square + r ** 2 + 2.0 * (_P * math.sqrt(r ** 2 - b ** 2) + _H * b)),
        'ball_mean': ({'mean_weights': mean},
                      _S ** 2 + m_square + r ** 2 + math.sqrt(2.0) * r * (_H - _P)),
        'box_mean': ({'upper': upper, 'mean_weights': mean},
                     _S ** 2 + m_square + 2.0 * b ** 2 + 2.0 * b * (_H - _P))}
    for name, (options, square) in cases.items():
        result = model.best_step(r, tolerance=1e-10, **options)
        expected = 2.0 * math.sqrt(square) / _CENTRE
        error = abs(result.gap - expected) / expected
        allowed = (np.linalg.norm(result.step) <= r * (1.0 + 1e-9)
                   and ('upper' not in options or result.step[2] <= b * (1.0 + 1e-9))
                   and ('mean_weights' not in options or abs(float(mean @ result.step)) <= 1e-9 * r))
        add(f'best_step_{name}', error <= _OPTIMUM_TOLERANCE and allowed, error=error, step=result.step.tolist(),
            iterations=result.iterations, evaluations=result.evaluations)


def _gradient_error(model):
    """Largest |gradient - central difference| at z = 0 / |gradient|."""
    _, gradient = model.soft_gap(np.zeros(model.n_variables), _GRADIENT_TEMPERATURE)
    difference = [(model.soft_gap(step, _GRADIENT_TEMPERATURE)[0] - model.soft_gap(-step, _GRADIENT_TEMPERATURE)[0])
                  / (2.0 * _DIFFERENCE_STEP) for step in _DIFFERENCE_STEP * np.eye(model.n_variables)]
    return float(np.abs(gradient - difference).max() / np.linalg.norm(gradient))


def _check_degenerate_gradient(add):
    """Five bands, three below the gap, two of these equal: random Hermitian derivatives, then the packed input, a
    correction that makes them equal at another design, and the origin moved there."""
    from .spectral_gap import SpectralGapModel
    generator = np.random.default_rng(3)
    levels = np.array([[1.0, 1.2, 1.2, 1.5, 1.6], [0.9, 1.1, 1.19, 1.45, 1.7]])
    draw = generator.standard_normal((2, 5, 5, 4)) + 1j * generator.standard_normal((2, 5, 5, 4))
    derivatives = 0.05 * (draw + draw.conj().transpose(0, 2, 1, 3))
    model = SpectralGapModel(levels, derivatives, 3)
    error = _gradient_error(model)
    add('gradient_at_degeneracy', error <= _GRADIENT_TOLERANCE, error=error)
    error = _gradient_error(SpectralGapModel(levels, derivatives.real, 3))
    add('gradient_real_matrices', error <= _GRADIENT_TOLERANCE, error=error)

    rows, columns = np.triu_indices(5)
    z = np.array([0.3, -0.2, 0.1, 0.25])
    packed = SpectralGapModel.from_packed(levels, derivatives[:, rows, columns], 3)
    add('packed_input_equal', np.array_equal(packed.levels(z), model.levels(z)))

    true_levels = levels + np.array([[0.02], [-0.01]])
    model.correct(z, true_levels)
    error = float(np.abs(model.levels(z) - true_levels).max())
    model.shift_origin(z)
    moved = float(np.abs(model.levels(np.zeros(4)) - true_levels).max())
    add('corrected_levels', max(error, moved) <= 1e-12, error=error, after_shift=moved)   # float64 round-off
    error = _gradient_error(model)
    add('gradient_after_correction', error <= _GRADIENT_TOLERANCE, error=error)

    def not_hermitian():
        try:
            SpectralGapModel(levels, 0.1 * draw, 3)
        except ValueError:
            return True
        return False
    add('not_hermitian_raises', not_hermitian())


def _check_projection(add):
    """P is the projection of y on a convex set exactly when (y - P) . (w - P) <= 0 for every w of the set: here with
    the ball, the box and the plane active together, w the projections of other points."""
    from .spectral_gap import _FeasibleSet
    generator = np.random.default_rng(5)
    n = 12
    lower, upper = -generator.uniform(0.0, 0.5, n), generator.uniform(0.0, 0.5, n)
    weights = generator.uniform(0.5, 1.5, n)
    region = _FeasibleSet(n, 0.7, lower, upper, weights)
    points = generator.standard_normal((20, n))
    projected = np.array([region.project(point) for point in points])
    violation = max(float(np.linalg.norm(projected, axis=1).max()) - 0.7, float(np.abs(projected @ weights).max()),
                    float((lower - projected).max()), float((projected - upper).max()))
    products = (points @ projected.T) - np.sum(points * projected, axis=1)[:, None]     # y . w - y . P
    products -= projected @ projected.T - np.sum(projected ** 2, axis=1)[:, None]       # - (P . w - P . P)
    # both conditions of the projection are met to 1e-10 of their scale; |y| is about 3.5
    add('projection', violation <= 1e-8 and float(products.max()) <= 1e-8, violation=violation,
        largest_product=float(products.max()))


def _check_trust_region(add):
    from .spectral_gap import accept
    outcomes = [accept(1.0, 0.9, 1.0), accept(1.0, 0.9, 1.0, 0.5), accept(1.0, 0.5, 1.0), accept(1.0, 0.2, 1.0),
                accept(1.0, -0.1, 1.0), accept(0.0, 0.0, 1.0)]
    add('trust_region', [accepted for accepted, _ in outcomes] == [True, True, True, True, False, False]
        and outcomes[0][1] > 1.0 and outcomes[1][1] == outcomes[2][1] == 1.0
        and all(radius < 1.0 for _, radius in outcomes[3:]), outcomes=[list(outcome) for outcome in outcomes])


def check_spectral_gap(add):
    """Fill the sub-checks through add(name, passed, **details) (model's SubChecks.add)."""
    _check_closed_form(add)
    _check_degenerate_gradient(add)
    _check_projection(add)
    _check_trust_region(add)
