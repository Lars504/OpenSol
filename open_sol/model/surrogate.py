"""Gaussian process regression of one number over a few parameters (numpy, scipy inside functions): kernels with one
length scale per parameter, hyper-parameters from the restricted likelihood with its gradient, prediction with its
uncertainty, leave-one-out errors in closed form, joint samples, and the bounded maximiser its users share.

Model, for points u scaled to about [0, 1] and values y of mean 0 and deviation 1:
  y = h(u) b + f(u) + noise,  f ~ GP(0, s2 g(r)),  r^2 = sum_j (du_j / l_j)^2,  noise ~ N(0, s2 q)
  h = (1) or (1, u - 1/2); b has a flat prior and is integrated out, s2 is replaced by its best value.
With R = g + q I and Q = R^-1 - R^-1 H (H^T R^-1 H)^-1 H^T R^-1 (n points, p columns of H):
  s2 = y^T Q y / (n - p)
  -log L = ((n - p) log(2 pi s2) + y^T Q y / s2 + log|R| + log|H^T R^-1 H|) / 2
  d(-log L) / dt = tr((Q - Q y y^T Q / s2) dR/dt) / 2
  leave one out, the trend refitted: error (Q y)_i / Q_ii, variance s2 / Q_ii
The uncertainty of the hyper-parameters is not included: with few points the predicted deviation is too small."""
import math

import numpy as np

MATERN = 'matern52'                    # twice differentiable functions: the safe choice
SQUARED_EXPONENTIAL = 'squared_exponential'   # infinitely smooth functions
KERNELS = (MATERN, SQUARED_EXPONENTIAL)
CONSTANT, LINEAR = 'constant', 'linear'
TRENDS = (CONSTANT, LINEAR)
FITTED_NOISE, NO_NOISE = 'fit', 'none'
NOISE_CHOICES = (FITTED_NOISE, NO_NOISE)

LENGTH_BOUNDS = (1e-2, 1e2)            # of a length scale, in units of the scaled parameter range
NOISE_BOUNDS = (1e-10, 1e2)            # of q = noise variance / s2; the floor bounds cond(R) by about n / 1e-10
JITTERS = (0.0, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6)   # added to the unit diagonal in this order until Cholesky succeeds
VARIANCE_FLOOR = 1e-24                 # of s2: values the trend fits to round-off leave nothing to the process
_BLOCK_ENTRIES = 4_000_000             # points x samples of one prediction block (32 MB per matrix)
_LEAST_DEVIATION = 1e-150              # its square is still a float64
_MAX_ITERATIONS = 200                  # of one likelihood search


def minimum_samples(n_parameters, trend) -> int:
    """Fewest points a fit takes: one per trend coefficient, length scale, noise and variance."""
    return trend_size(n_parameters, trend) + n_parameters + 2


def trend_size(n_parameters, trend) -> int:
    return 1 if trend == CONSTANT else 1 + n_parameters


def trend_basis(points, trend) -> np.ndarray:
    """H (n, p) of scaled points (n, d)."""
    ones = np.ones((points.shape[0], 1))
    return ones if trend == CONSTANT else np.hstack([ones, points - 0.5])


def correlation(kernel, squared):
    """(g, w) of squared scaled distances r^2: the correlation g(r) and w = -2 dg/d(r^2), so that
    dg/dlog(l_j) = w (du_j / l_j)^2."""
    if kernel == SQUARED_EXPONENTIAL:
        values = np.exp(-0.5 * squared)
        return values, values
    if kernel != MATERN:
        raise ValueError(f"unknown kernel {kernel!r}; valid: {', '.join(KERNELS)}")
    distance = np.sqrt(5.0 * squared)
    decay = np.exp(-distance)
    slope = (1.0 + distance) * decay
    return slope + distance ** 2 / 3.0 * decay, 5.0 / 3.0 * slope


def squared_differences(points) -> np.ndarray:
    """(d, n n) squared coordinate differences of all pairs: shared by every likelihood evaluation (and by the
    results of one study), d n^2 float64 in memory."""
    return np.stack([np.subtract.outer(column, column).ravel() ** 2 for column in points.T])


def _cholesky(matrix, added):
    """(lower factor of matrix + (added + jitter) I, jitter) with the first of JITTERS that works; ValueError."""
    from scipy.linalg import LinAlgError, cholesky
    size = matrix.shape[0]
    for jitter in JITTERS:
        shifted = np.array(matrix)
        shifted.flat[::size + 1] += added + jitter
        try:
            return cholesky(shifted, lower=True, overwrite_a=True, check_finite=False), jitter
        except LinAlgError:
            continue
    raise ValueError(f'the correlation matrix of {size} points is not positive definite even with {JITTERS[-1]:g} on '
                     'its diagonal')


def _whitened_fit(factor, basis, values):
    """(q, r, c, e) of the generalised least squares fit: q r = L^-1 H, c = q^T L^-1 y (r b = c), e the residual of
    L^-1 y, so y^T Q y = e^T e and Q y = L^-T e without the cancellation of the textbook formula."""
    from scipy.linalg import solve_triangular
    whitened = solve_triangular(factor, np.column_stack([basis, values]), lower=True, check_finite=False)
    q, r = np.linalg.qr(whitened[:, :-1])
    coefficients = q.T @ whitened[:, -1]
    residual = whitened[:, -1] - q @ coefficients
    return q, r, coefficients, residual - q @ (q.T @ residual)


def _variance(residual, trend_columns) -> float:
    return max(float(residual @ residual) / (residual.size - trend_columns), VARIANCE_FLOOR)


def negative_log_likelihood(logs, squares, basis, values, kernel):
    """(-log L, its gradient) at logs = (log l_1 .. log l_d, log q); squares from squared_differences."""
    from scipy.linalg import solve_triangular
    from scipy.linalg.lapack import dpotri
    size, columns = basis.shape
    inverse_squares, ratio = np.exp(-2.0 * logs[:-1]), math.exp(logs[-1])
    values_g, weights = correlation(kernel, (inverse_squares @ squares).reshape(size, size))
    factor, _ = _cholesky(values_g, ratio)
    q, r, _, residual = _whitened_fit(factor, basis, values)
    variance = _variance(residual, columns)
    objective = (0.5 * ((size - columns) * math.log(2.0 * math.pi * variance) + float(residual @ residual) / variance)
                 + float(np.sum(np.log(np.diagonal(factor)))) + float(np.sum(np.log(np.abs(np.diagonal(r))))))
    inverse, info = dpotri(factor, lower=1)
    if info != 0:
        raise ValueError(f'the inverse of the correlation matrix failed (dpotri info {info})')
    projected = np.tril(inverse) + np.tril(inverse, -1).T
    side = solve_triangular(factor, np.column_stack([q, residual / math.sqrt(variance)]), lower=True, trans='T',
                            check_finite=False)
    projected -= side @ side.T   # Q - Q y y^T Q / s2
    gradient = np.empty(logs.size)
    gradient[:-1] = 0.5 * inverse_squares * (squares @ (projected * weights).ravel())
    gradient[-1] = 0.5 * ratio * float(np.trace(projected))
    return objective, gradient


class GaussianProcess:
    """The regression at given hyper-parameters: points (n, d) scaled, values (n,), length_scales (d,), noise_ratio q;
    signal_variance: s2, from the data when None. weights = Q y, coefficients = b, jitter as _cholesky used it."""

    def __init__(self, points, values, kernel, trend, length_scales, noise_ratio, signal_variance=None):
        from scipy.linalg import solve_triangular
        if trend not in TRENDS:
            raise ValueError(f"unknown trend {trend!r}; valid: {', '.join(TRENDS)}")
        self.points = np.array(points, dtype=np.float64)
        self.values = np.array(values, dtype=np.float64)
        self.kernel, self.trend = kernel, trend
        self.length_scales = np.array(length_scales, dtype=np.float64)
        self.noise_ratio = float(noise_ratio)
        self._scaled = self.points / self.length_scales
        values_g, _ = correlation(kernel, self._squared_distances(self.points))
        self._factor, self.jitter = _cholesky(values_g, self.noise_ratio)
        basis = trend_basis(self.points, trend)
        self._q, self._r, projected, residual = _whitened_fit(self._factor, basis, self.values)
        self.signal_variance = (_variance(residual, basis.shape[1]) if signal_variance is None
                                else float(signal_variance))
        self.coefficients = solve_triangular(self._r, projected, check_finite=False)
        self.weights = solve_triangular(self._factor, residual, lower=True, trans='T', check_finite=False)

    @property
    def noise_std(self) -> float:
        return math.sqrt(self.noise_ratio * self.signal_variance)

    def _squared_distances(self, points):
        from scipy.spatial.distance import cdist
        return cdist(points / self.length_scales, self._scaled, 'sqeuclidean')

    def _whitened(self, points):
        """(mean, V, B) of a block: V = L^-1 g^T and B = r^-T (h - g R^-1 H)^T, so that the covariance of f is
        s2 (g(u, u') - V^T V + B^T B)."""
        from scipy.linalg import solve_triangular
        values_g, _ = correlation(self.kernel, self._squared_distances(points))
        basis = trend_basis(points, self.trend)
        mean = basis @ self.coefficients + values_g @ self.weights
        inner = solve_triangular(self._factor, values_g.T, lower=True, check_finite=False)
        trend = solve_triangular(self._r, basis.T - self._r.T @ (self._q.T @ inner), trans='T', check_finite=False)
        return mean, inner, trend

    def predict(self, points):
        """(mean, standard deviation) of f + trend, without the noise, at scaled points (m, d); in blocks."""
        points = np.asarray(points, dtype=np.float64)
        mean, variance = np.empty(points.shape[0]), np.empty(points.shape[0])
        block = max(1, _BLOCK_ENTRIES // self.values.size)
        for start in range(0, points.shape[0], block):
            part = slice(start, start + block)
            mean[part], inner, trend = self._whitened(points[part])
            variance[part] = 1.0 - np.sum(inner ** 2, axis=0) + np.sum(trend ** 2, axis=0)
        return mean, np.sqrt(self.signal_variance * np.maximum(variance, 0.0))

    def mean(self, points) -> np.ndarray:
        """predict()[0] alone: no triangular solve."""
        points = np.asarray(points, dtype=np.float64)
        mean = np.empty(points.shape[0])
        block = max(1, _BLOCK_ENTRIES // self.values.size)
        for start in range(0, points.shape[0], block):
            part = points[start:start + block]
            mean[start:start + block] = (trend_basis(part, self.trend) @ self.coefficients
                                         + correlation(self.kernel, self._squared_distances(part))[0] @ self.weights)
        return mean

    def mean_gradient(self, points) -> np.ndarray:
        """(m, d) derivatives of the mean by the scaled coordinates."""
        points = np.asarray(points, dtype=np.float64)
        gradient = np.empty_like(points)
        block = max(1, _BLOCK_ENTRIES // self.values.size)
        for start in range(0, points.shape[0], block):
            part = points[start:start + block]
            pull = correlation(self.kernel, self._squared_distances(part))[1] * self.weights
            gradient[start:start + block] = ((pull @ self.points - part * pull.sum(axis=1, keepdims=True))
                                             / self.length_scales ** 2)
        return gradient if self.trend == CONSTANT else gradient + self.coefficients[1:]

    def covariance(self, points):
        """(mean (m,), covariance (m, m) of f + trend) at scaled points."""
        points = np.asarray(points, dtype=np.float64)
        mean, inner, trend = self._whitened(points)
        from scipy.spatial.distance import cdist
        scaled = points / self.length_scales
        prior, _ = correlation(self.kernel, cdist(scaled, scaled, 'sqeuclidean'))
        return mean, self.signal_variance * (prior - inner.T @ inner + trend.T @ trend)

    def draws(self, points, count, generator) -> np.ndarray:
        """(count, m) functions drawn from the regression, evaluated together at scaled points (m, d)."""
        mean, covariance = self.covariance(points)
        factor, _ = _cholesky(covariance / self.signal_variance, 0.0)
        scores = generator.standard_normal((count, mean.size))
        return mean + math.sqrt(self.signal_variance) * (scores @ factor.T)

    def leave_one_out(self):
        """(error y_i - prediction, its predicted standard deviation with the noise) of every point predicted from the
        others at the same hyper-parameters."""
        from scipy.linalg import solve_triangular
        inverse = solve_triangular(self._factor, np.eye(self.values.size), lower=True, check_finite=False)
        inverse -= self._q @ (self._q.T @ inverse)
        diagonal = np.sum(inverse ** 2, axis=0)   # Q_ii
        return self.weights / diagonal, np.sqrt(self.signal_variance / diagonal)

    def extended(self, points, values) -> 'GaussianProcess':
        """The regression with further points, at the same hyper-parameters and variance."""
        return GaussianProcess(np.vstack([self.points, points]), np.concatenate([self.values, values]), self.kernel,
                               self.trend, self.length_scales, self.noise_ratio, self.signal_variance)


def fit_gaussian_process(points, values, kernel=MATERN, trend=LINEAR, noise=FITTED_NOISE, starts=5, seed=0,
                         squares=None, first=None) -> GaussianProcess:
    """GaussianProcess at the hyper-parameters of the largest restricted likelihood found by bounded quasi-Newton
    searches (L-BFGS-B) from `starts` points: a moderate one, then random ones of numpy's generator at seed; first
    (length scales, noise ratio) replaces the moderate one. noise 'none' keeps the ratio at its floor. ValueError for
    too few points or points that do not determine the trend."""
    from scipy.optimize import minimize
    points, values = np.asarray(points, dtype=np.float64), np.asarray(values, dtype=np.float64)
    size, dimensions = points.shape
    for value, choices, name in ((kernel, KERNELS, 'kernel'), (trend, TRENDS, 'trend'),
                                 (noise, NOISE_CHOICES, 'noise')):
        if value not in choices:
            raise ValueError(f"unknown {name} {value!r}; valid: {', '.join(choices)}")
    if isinstance(starts, bool) or not isinstance(starts, int) or starts < 1:
        raise ValueError(f'starts must be a whole number of at least 1, got {starts!r}')
    if size < minimum_samples(dimensions, trend):
        raise ValueError(f'{size} usable runs: a surrogate of {dimensions} parameters with a {trend} trend needs at '
                         f'least {minimum_samples(dimensions, trend)} (about 10 per parameter to be useful)')
    basis = trend_basis(points, trend)
    if np.linalg.matrix_rank(basis) < basis.shape[1]:
        raise ValueError("the runs do not determine a linear trend: their parameters lie on a line or plane; use trend "
                         "'constant'")
    squares = squared_differences(points) if squares is None else squares
    bounds = np.log([LENGTH_BOUNDS] * dimensions + [NOISE_BOUNDS])
    generator, typical = np.random.default_rng(seed), math.sqrt(dimensions)
    candidates = [np.log([0.5 * typical] * dimensions + [1e-4]) if first is None
                  else np.log([*first[0], first[1]])]
    for _ in range(starts - 1):
        candidates.append(np.log(typical) * np.append(np.ones(dimensions), 0.0)
                          + generator.uniform(np.log([0.1] * dimensions + [1e-8]), np.log([3.0] * dimensions + [1e-2])))
    free = dimensions + int(noise == FITTED_NOISE)

    def objective(searched):
        logs = np.append(searched, bounds[-1, 0]) if free == dimensions else searched
        value, gradient = negative_log_likelihood(logs, squares, basis, values, kernel)
        return value, gradient[:free]
    best_value, best = math.inf, None
    for candidate in candidates:
        start = np.clip(candidate, bounds[:, 0], bounds[:, 1])[:free]
        result = minimize(objective, start, jac=True, method='L-BFGS-B', bounds=bounds[:free].tolist(),
                          options={'maxiter': _MAX_ITERATIONS})
        if result.fun < best_value:   # a search stopped by its line search still counts with its best point
            best_value, best = float(result.fun), np.asarray(result.x)
    if best is None:
        raise ValueError('no likelihood search of the surrogate gave a finite value')
    logs = np.append(best, bounds[-1, 0]) if free == dimensions else best
    return GaussianProcess(points, values, kernel, trend, np.exp(logs[:-1]), math.exp(logs[-1]))


def interval_probability(mean, std, lower, upper) -> np.ndarray:
    """P(lower <= X <= upper) of X ~ N(mean, std^2); std 0 is allowed, the limits may be infinite."""
    from scipy.special import ndtr
    std = np.maximum(std, _LEAST_DEVIATION)
    low, high = (lower - mean) / std, (upper - mean) / std
    upper_tail = low > 0.0   # each side from its own tail: 1 - p would lose small probabilities
    return np.maximum(np.where(upper_tail, ndtr(-low) - ndtr(-high), ndtr(high) - ndtr(low)), 0.0)


def log_expected_improvement(mean, std, best) -> np.ndarray:
    """log E[max(best - X, 0)] of X ~ N(mean, std^2) (the expected improvement of a minimisation): log(std h(z)) with
    z = (best - mean) / std and h(z) = phi(z) + z Phi(z), finite where the improvement itself underflows."""
    from scipy.special import erfcx, ndtr
    mean, std = np.broadcast_arrays(np.asarray(mean, dtype=np.float64), np.maximum(std, _LEAST_DEVIATION))
    z = np.asarray((best - mean) / std)
    log_density = -0.5 * z ** 2 - 0.5 * math.log(2.0 * math.pi)
    result = np.empty_like(z)
    near, far = z > -1.0, z <= -50.0
    middle = ~(near | far)
    result[near] = np.log(np.exp(log_density[near]) + z[near] * ndtr(z[near]))
    result[middle] = log_density[middle] + np.log1p(
        z[middle] * math.sqrt(0.5 * math.pi) * erfcx(-z[middle] / math.sqrt(2.0)))
    result[far] = log_density[far] - 2.0 * np.log(-z[far]) + np.log1p(-3.0 / z[far] ** 2)   # to 15 / z^4
    return result + np.log(std)


def maximise(score, dimensions, seeds, generator):
    """(point (d,), score) of the largest score(points (m, d)) -> (m,) found in the unit cube by differential
    evolution (derivative-free, many local maxima allowed); seeds (k, d): points the first population holds."""
    count = min(max(40, 20 * dimensions), 200)
    population = generator.random((count, dimensions))
    seeds = np.clip(np.asarray(seeds, dtype=np.float64).reshape(-1, dimensions), 0.0, 1.0)[:count // 2]
    population[:len(seeds)] = seeds
    scores = np.asarray(score(population), dtype=np.float64)
    rows = np.arange(count)
    for _ in range(100 + 20 * dimensions):
        first, second = generator.integers(0, count, (2, count))
        trial = (population + generator.random((count, 1)) * (population[np.argmax(scores)] - population)
                 + generator.uniform(0.4, 0.9, (count, 1)) * (population[first] - population[second]))
        crossed = generator.random(trial.shape) < 0.8
        crossed[rows, generator.integers(0, dimensions, count)] = True
        trial = np.clip(np.where(crossed, trial, population), 0.0, 1.0)
        trial_scores = np.asarray(score(trial), dtype=np.float64)
        better = trial_scores >= scores
        population[better], scores[better] = trial[better], trial_scores[better]
        if np.all(np.ptp(population, axis=0) < 1e-7):
            break
    best = int(np.argmax(scores))
    return population[best], float(scores[best])
