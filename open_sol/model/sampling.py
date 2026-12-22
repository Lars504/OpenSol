"""Random parameter sets and their statistics on plain numbers (numpy and the standard library, no scipy): marginal
distributions, plain random and Latin hypercube samples with correlations, summary statistics, the Wilson interval of
a yield and standardised regression coefficients. The parameter study (model.parameter_study) is built on them."""
import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

DISTRIBUTIONS = ('normal', 'uniform', 'truncated_normal', 'lognormal')
SAMPLING_METHODS = ('monte_carlo', 'latin_hypercube')
PERCENTILES = (5, 50, 95)
CONFIDENCE = 0.95            # of the Wilson interval of a yield
MAX_SIGMA = 8.0              # largest |k| of a 'k sigma' value: Phi(-8) = 6e-16 still resolves in float64
MIN_KEPT_PROBABILITY = 1e-3  # a truncated normal must keep this share of its normal
_EIGENVALUE_SLACK = 1e-10    # a correlation matrix may miss semidefinite by this round-off
_PIVOT_FLOOR = 1e-10         # correlation_factor: a smaller squared pivot is a direction without variance
_STANDARD_NORMAL = NormalDist()
_UNIT_STEP = 2.0 ** -53      # keeps the stratified probabilities strictly inside (0, 1)

normal_cdf = np.vectorize(lambda z: 0.5 * math.erfc(-z / math.sqrt(2.0)), otypes=[np.float64])
normal_quantile = np.vectorize(_STANDARD_NORMAL.inv_cdf, otypes=[np.float64])


@dataclass(frozen=True)
class Marginal:
    """Distribution of one parameter as a function of a standard normal score z (values(z): the quantile of
    Phi(z)), so 'k sigma' means the same probability for every distribution. spread (> 0, in the parameter's unit):
    normal and truncated_normal the standard deviation of the normal, uniform the half width, lognormal the standard
    deviation of the value. nominal: the mean of the normal (before the cut), the centre of the uniform interval, the
    median of the lognormal. lower / upper: the cut of truncated_normal (+-inf = none)."""
    distribution: str
    nominal: float
    spread: float
    lower: float = -math.inf
    upper: float = math.inf

    def kept_probability(self) -> float:
        """Share of the normal inside [lower, upper]."""
        below, above = self._cut_probabilities()
        return 1.0 - below - above

    def _cut_probabilities(self):
        return (float(normal_cdf((self.lower - self.nominal) / self.spread)),
                float(normal_cdf((self.nominal - self.upper) / self.spread)))

    def values(self, z) -> np.ndarray:
        """Parameter values (float64, the shape of z) of standard normal scores."""
        z = np.asarray(z, dtype=np.float64)
        if self.distribution == 'normal':
            return self.nominal + self.spread * z
        if self.distribution == 'uniform':
            return self.nominal + self.spread * (normal_cdf(z) - normal_cdf(-z))
        if self.distribution == 'lognormal':
            # median m, variance m^2 u (u - 1) with u = exp(sigma_log^2), solved for the given standard deviation
            ratio = self.spread / self.nominal
            sigma_log = math.sqrt(math.log(0.5 * (1.0 + math.sqrt(1.0 + 4.0 * ratio ** 2))))
            return self.nominal * np.exp(sigma_log * z)
        if self.distribution != 'truncated_normal':
            raise ValueError(f'unknown distribution {self.distribution!r}')
        below, above = self._cut_probabilities()
        kept = 1.0 - below - above
        # each half from its own tail: 1 - p would lose the small upper probabilities
        lower_tail, upper_tail = below + kept * normal_cdf(z), above + kept * normal_cdf(-z)
        use_lower = lower_tail <= 0.5
        score = np.where(use_lower, 1.0, -1.0) * normal_quantile(np.where(use_lower, lower_tail, upper_tail))
        return np.clip(self.nominal + self.spread * score, self.lower, self.upper)

    def sign_change_probability(self) -> float:
        """Probability of a value on the other side of 0 than the nominal (normal and uniform; 0 for a nominal of 0,
        and for the others: a lognormal has none, a truncated normal has the bounds the user gave)."""
        if self.nominal == 0.0:
            return 0.0
        if self.distribution == 'normal':
            return float(normal_cdf(-abs(self.nominal) / self.spread))
        if self.distribution == 'uniform':
            return max(0.0, 0.5 * (1.0 - abs(self.nominal) / self.spread))
        return 0.0


# ---- correlated normal scores ----
def correlation_matrix(names, pairs) -> np.ndarray:
    """(n, n) correlation matrix of names from [(name, name, coefficient)]; pairs not listed are uncorrelated."""
    index = {name: position for position, name in enumerate(names)}
    matrix = np.eye(len(names))
    for first, second, coefficient in pairs:
        matrix[index[first], index[second]] = matrix[index[second], index[first]] = float(coefficient)
    return matrix


def smallest_eigenvalue(matrix) -> float:
    return float(np.linalg.eigvalsh(matrix)[0])


def is_semidefinite(matrix) -> bool:
    return smallest_eigenvalue(matrix) >= -_EIGENVALUE_SLACK


def correlation_factor(matrix) -> np.ndarray:
    """Lower triangular L with L L^T = matrix (positive semidefinite): Cholesky with a zero column at a zero pivot, so a
    coefficient of +-1 works and the factor is unique (an eigenvector factor would depend on the LAPACK build)."""
    matrix = np.asarray(matrix, dtype=np.float64)
    factor = np.zeros_like(matrix)
    for column in range(matrix.shape[0]):
        remainder = matrix[column:, column] - factor[column:, :column] @ factor[column, :column]
        if remainder[0] > _PIVOT_FLOOR:
            factor[column:, column] = remainder / math.sqrt(remainder[0])
    return factor


def minimum_samples(method, n_parameters, correlated) -> int:
    """Smallest sample count of a method: 2, a correlated Latin hypercube n_parameters + 2 (normal_scores inverts the
    sample correlation of its scores)."""
    return n_parameters + 2 if method == 'latin_hypercube' and correlated else 2


def normal_scores(method, n_samples, correlation, seed) -> np.ndarray:
    """(n_samples, n) standard normal scores with the correlation matrix, from numpy's default generator at seed.
    'monte_carlo': independent rows z L^T (the rows of a smaller n_samples are the first rows of a larger one).
    'latin_hypercube': per parameter one value in each of n_samples intervals of equal probability, in random order; a
    correlation is imposed by reordering each column (Iman and Conover, 1982): every column keeps its stratification,
    and only the correlation of the finite sample is approximate (the ranks, not the values, follow the target).
    L times independent stratified columns would give the exact target but destroy the strata of every parameter
    after the first, which are the reason to use the method."""
    correlation = np.asarray(correlation, dtype=np.float64)
    n_parameters = correlation.shape[0]
    generator = np.random.default_rng(seed)
    correlated = bool(np.any(correlation != np.eye(n_parameters)))
    if n_samples < minimum_samples(method, n_parameters, correlated):
        raise ValueError(f'{method} of {n_parameters} parameters needs at least '
                         f'{minimum_samples(method, n_parameters, correlated)} samples, got {n_samples}')
    if method == 'monte_carlo':
        scores = generator.standard_normal((n_samples, n_parameters))
        return scores @ correlation_factor(correlation).T if correlated else scores
    if method != 'latin_hypercube':
        raise ValueError(f"unknown sampling method {method!r}; valid: {', '.join(SAMPLING_METHODS)}")
    strata = np.column_stack([generator.permutation(n_samples) for _ in range(n_parameters)])
    probability = (strata + generator.random((n_samples, n_parameters))) / n_samples
    scores = normal_quantile(np.clip(probability, _UNIT_STEP, 1.0 - _UNIT_STEP))
    if not correlated:
        return scores
    # target scores with exactly the wanted sample correlation; the columns of `scores` take over their ranks
    whitening = np.linalg.inv(np.linalg.cholesky(np.corrcoef(scores, rowvar=False)))
    standardised = (scores - scores.mean(axis=0)) / scores.std(axis=0)
    target = standardised @ (correlation_factor(correlation) @ whitening).T
    ranks = np.argsort(np.argsort(target, axis=0, kind='stable'), axis=0, kind='stable')
    return np.take_along_axis(np.sort(scores, axis=0), ranks, axis=0)


# ---- statistics ----
def summary_statistics(values, sampled=True) -> dict:
    """{'n', 'min', 'max'} of finite values and, of a random sample, also mean, std (n - 1), standard_error (std /
    sqrt(n): of a Latin hypercube an upper estimate) and percentiles {'5', '50', '95'} (linear interpolation); None
    where the count does not give them."""
    values = np.asarray(values, dtype=np.float64)
    n = int(values.size)
    record = {'n': n, 'min': float(values.min()) if n else None, 'max': float(values.max()) if n else None}
    if not sampled:
        return record
    std = float(values.std(ddof=1)) if n > 1 else None
    record.update(mean=float(values.mean()) if n else None, std=std,
                  standard_error=None if std is None else std / math.sqrt(n),
                  percentiles={str(level): (float(np.percentile(values, level)) if n else None)
                               for level in PERCENTILES})
    return record


def wilson_interval(passed, total, confidence=CONFIDENCE) -> list:
    """[low, high] Wilson score interval of a pass probability seen as passed of total; [0, 1] without a run."""
    if total < 1:
        return [0.0, 1.0]
    z = _STANDARD_NORMAL.inv_cdf(0.5 * (1.0 + confidence))
    share, weight = passed / total, z * z / total
    centre = (share + 0.5 * weight) / (1.0 + weight)
    half = z * math.sqrt(share * (1.0 - share) / total + 0.25 * weight / total) / (1.0 + weight)
    return [0.0 if passed == 0 else max(0.0, centre - half), 1.0 if passed == total else min(1.0, centre + half)]


def linear_sensitivity(samples, values, names) -> dict:
    """Least-squares line values = a + sum_j slope_j x_j over the samples (n, len(names)): {'coefficients': {name:
    {'standardised' (slope std(x) / std(values)), 'standard_error' (of it), 'slope'}}, 'r_squared', 'note'};
    coefficients None and the reason in note when the fit is not determined."""
    samples, values = np.asarray(samples, dtype=np.float64), np.asarray(values, dtype=np.float64)
    n, n_parameters = samples.shape

    def without(note):
        return {'coefficients': None, 'r_squared': None, 'note': note}
    if n < n_parameters + 2:
        return without(f'{n} usable samples: a fit of {n_parameters} parameters needs at least {n_parameters + 2}')
    spread, value_spread = samples.std(axis=0, ddof=1), float(values.std(ddof=1))
    if not value_spread > 1e-12 * float(np.max(np.abs(values))):
        return without('the result does not vary')
    if not np.all(spread > 0.0):
        return without('a parameter does not vary over the usable samples')
    x = (samples - samples.mean(axis=0)) / spread
    y = (values - values.mean()) / value_spread
    coefficients, _, rank, _ = np.linalg.lstsq(x, y, rcond=1e-8)
    if rank < n_parameters:
        return without('the parameters are fully correlated: their effects cannot be told apart')
    residual = float(np.sum((y - x @ coefficients) ** 2))
    errors = np.sqrt(residual / (n - n_parameters - 1) * np.diag(np.linalg.inv(x.T @ x)))
    return {'coefficients': {name: {'standardised': float(coefficients[index]),
                                    'standard_error': float(errors[index]),
                                    'slope': float(coefficients[index] * value_spread / spread[index])}
                             for index, name in enumerate(names)},
            'r_squared': 1.0 - residual / (n - 1), 'note': ''}
