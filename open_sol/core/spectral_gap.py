"""Matrix model of the gap between two bands over many Bloch vectors: the bands around the gap with all first
derivatives of their projected Hermitian matrix by the design variables, and the step that opens the gap most inside a
trust region. The gradient of one eigenvalue jumps where bands cross; here crossings are exact (numpy or cupy)."""
# Model. At the current design the m bands around the gap at Bloch vector k have levels w_k (ascending, n_below of them
# below the gap) and mass-normalised eigenvectors x_kn. With B_kd,ij = x_ki^H (dL_k / dz_d) x_kj (a mass
# M that depends on the design: dL - (w_ki + w_kj) / 2 dM), first-order degenerate perturbation theory gives
#     H_k(z) = diag(w_k) + sum_d z_d B_kd,
# whose m eigenvalues are the levels of the design z. It drops the coupling to the bands that were not kept and the
# second derivatives, so it holds while the shifts are small against the distance to the dropped bands: `best_step`
# keeps |z| <= radius, `accept` judges the step by the true bands, `correct` puts true levels into the model.
#
# Storage. B is Hermitian, so only its pairs i <= j are kept, in the order of np.triu_indices(m) (row by row):
# (nk, np, nd) with np = m (m + 1) / 2, complex64 or float32. Both contractions, sum_d B z and sum_kp c B, are one BLAS
# call on that array flattened to (nk np, nd). The small matrices and the levels are float64 / complex128.
#
# Gap. With all levels sorted per k, l = max_k w_k,n_below and u = min_k w_k,n_below+1 (counted from 1) give the relative
# gap g = 2 (u - l) / (u + l). Where a level crosses THROUGH the gap at some k (bands n_below and n_below + 1 touch),
# l >= u: the split of the sorted levels still defines a continuous g <= 0, the overlap of the two groups. So the
# model may start from overlapping bands; only the gradient has a kink at the touching point, and there the two levels
# part in every direction, i.e. g has a valley and an ascent leaves it.
#
# Soft gap at temperature T (weights c_k > 0, default 1):
#     l = T log sum_kn c_k exp(L_kn / T),    u = -T log sum_kn c_k exp(-U_kn / T)    (L lower, U upper levels),
# evaluated with the largest L / smallest U taken out of the exponentials. For c_k >= 1, l >= max L and u <= min U: the
# soft gap is a lower bound of the gap, by at most about T (log N_l + log N_u) / (middle of the gap) for N levels.
#
# Gradient. o_kn = dg / dw_kn: dl / dL = softmax p_kn, du / dU = softmax q_kn, dg / dl = -4 u / (u + l)^2 and
# dg / du = 4 l / (u + l)^2. With H = V diag(w) V^H and dw_n = v_n^H dH v_n,
#     dg = sum_kn o_kn v_kn^H dH_k v_kn = sum_k tr(P_k dH_k),    P_k = V_k diag(o_k) V_k^H.
# At a crossing inside one group v_n is arbitrary within the degenerate space and dw_n jumps, but o depends on the level
# alone, so it is equal there and P_k is the same for every choice of V: g is smooth across it. Only a different o for
# equal levels (one in each group, the touching point above) leaves a kink.
# In stored pairs, with P and B Hermitian: tr(P B) = sum_ij P_ij B_ji = sum_ij P_ij conj(B_ij); the terms (i, j) and
# (j, i) are conjugates of each other, so
#     dg / dz_d = Re sum_k sum_{i <= j} f_ij conj(P_k,ij) B_kd,ij,    f_ij = 1 for i = j, 2 for i < j.
#
# Correction. With H(z1) = V diag(w) V^H and the true levels t at z1, H + V diag(t - w) V^H has the levels t at z1 and
# unchanged derivatives: the constant matrix stands for the dropped bands and the curvature.
#
# Step. Maximise the soft gap over the convex set {|z| <= radius, lower <= z <= upper, a . z = 0} at falling
# temperatures, each started from the last result. Projected quasi-Newton (Schmidt et al., AISTATS 2009): the L-BFGS
# quadratic of -g is minimised over the set by projected gradients with Barzilai-Borwein lengths, without evaluating
# the model, and a backtracking line search along that feasible direction follows. Scaling only the unprojected
# L-BFGS step would not converge where the ball is active, which is the usual end of a trust-region step. The vectors
# of the optimiser are host numpy: each evaluation reads the gap and its gradient once.
# Projection of y: the KKT conditions give z = clip(t y - nu a, lower, upper), t in (0, 1] from the ball and nu from the
# plane. a . z falls with nu (piecewise linear: Newton inside a bracket), |z| grows with t (regula falsi). z = 0 is
# required to be feasible, so a solution always exists and shrinking z keeps it in the set.
import math
from dataclasses import dataclass

import numpy as np

from .backend import array_module_of, to_host

TEMPERATURES = (2e-3, 7e-4, 2.5e-4, 1e-4)   # of best_step, relative to the middle of the gap

_HERMITIAN_TOLERANCE = 1e-4     # |B - B^H| / largest |B|: single precision integrals pass, a wrong conjugation does not
_ARMIJO = 1e-4                  # share of the expected gain a line search step must reach
_LINE_SEARCH_STEPS = 15
_MEMORY = 10                    # L-BFGS pairs
_CURVATURE_SHARE = 1e-8         # s . y / (|s| |y|) below this: no curvature pair
_MODEL_STEPS = 25               # projected gradient steps on the L-BFGS quadratic
_MODEL_TOLERANCE = 1e-6         # they stop when the expected gain falls to this share of the first one
_PROJECTION_TOLERANCE = 1e-10   # of |z| = radius (per radius) and of a . z = 0 (per a . largest |z|)
_BOUND_TOLERANCE = 1e-9         # x radius: a bound this far on the wrong side of 0 is round-off

# accept(): thresholds of actual / predicted gain
ACCEPT_RATIO = 0.1              # smaller: rejected
POOR_RATIO = 0.25               # smaller: the radius shrinks
GOOD_RATIO = 0.75               # larger: the radius grows, if the step used it
_SHRINK, _GROW = 0.4, 1.5
_RADIUS_USED = 0.8              # |step| / radius from which the radius limited the step


@dataclass(frozen=True, eq=False)
class GapStep:
    """Result of SpectralGapModel.best_step."""
    step: object        # (nd,) float64 on the backend of the model; zero when nothing opens the gap further
    gap: float          # relative gap of the model at the step (not the soft one)
    start_gap: float    # relative gap of the model at z = 0
    iterations: int     # quasi-Newton iterations over all temperatures
    evaluations: int    # soft gaps with gradient computed


class SpectralGapModel:
    """Levels H_k(z) = diag(levels_k) + sum_d z_d B_kd of the bands around a gap (module header). levels (nk, m)
    ascending, n_below of them below the gap; derivatives (nk, m, m, nd) Hermitian in (m, m). The backend is that of the
    derivatives. k_weights (nk,) > 0 count a Bloch vector more or less in the soft gap only. z is always the change from
    the origin (at first the design of the derivatives; `shift_origin`); it may be a host or a device array."""

    def __init__(self, levels, derivatives, n_below, *, k_weights=None):
        if derivatives.ndim != 4 or derivatives.shape[1] != derivatives.shape[2]:
            raise ValueError(f'derivatives must have the shape (nk, m, m, nd), got {derivatives.shape} (stored pairs '
                             '(nk, m (m + 1) / 2, nd): SpectralGapModel.from_packed)')
        xp = array_module_of(derivatives)
        rows, columns = (xp.asarray(index) for index in np.triu_indices(derivatives.shape[1]))
        packed = derivatives[:, rows, columns]
        mismatch = float(xp.abs(packed - derivatives[:, columns, rows].conj()).max()) if packed.size else 0.0
        self._set(levels, packed, n_below, k_weights, mismatch)

    @classmethod
    def from_packed(cls, levels, packed, n_below, *, k_weights=None):
        """The model from the pairs i <= j only: packed (nk, m (m + 1) / 2, nd) in the order of np.triu_indices(m). A
        contiguous complex64 / float32 array is kept without a copy: do not write into it afterwards."""
        model = cls.__new__(cls)
        model._set(levels, packed, n_below, k_weights, 0.0)
        return model

    def _set(self, levels, packed, n_below, k_weights, mismatch):
        xp = self.xp = array_module_of(packed)
        levels = self._array(levels, np.float64)
        if levels.ndim != 2 or not levels.shape[0]:
            raise ValueError(f'levels must have the shape (nk, m), got {levels.shape}')
        self.n_k, self.n_bands = levels.shape
        self.n_below = int(n_below)
        if self.n_below != n_below or not 1 <= self.n_below < self.n_bands:
            raise ValueError(f'n_below must be an integer from 1 to {self.n_bands - 1} (bands kept - 1), got {n_below!r}')
        self._check_levels(levels, 'levels')
        n_pairs = self.n_bands * (self.n_bands + 1) // 2
        if packed.ndim != 3 or packed.shape[:2] != (self.n_k, n_pairs) or not packed.shape[2]:
            raise ValueError(f'derivatives of {self.n_k} Bloch vectors and {self.n_bands} bands need {n_pairs} pairs '
                             f'(nk, pairs, nd), got {packed.shape}')
        self.n_variables = packed.shape[2]
        self.is_complex = bool(xp.iscomplexobj(packed))
        self._pair_dtype = np.complex64 if self.is_complex else np.float32
        self._matrix_dtype = np.complex128 if self.is_complex else np.float64
        packed = packed.astype(self._pair_dtype, copy=False)

        rows, columns = np.triu_indices(self.n_bands)
        diagonal = np.flatnonzero(rows == columns)
        # largest entry from the views of the real and imaginary parts: no temporary of the size of B; nan stays nan
        parts = (packed.real, packed.imag) if self.is_complex else (packed,)
        largest = float(xp.stack([bound for part in parts for bound in (part.max(), -part.min())]).max())
        if not math.isfinite(largest):
            raise ValueError('the derivatives have non-finite entries')
        if self.is_complex:
            mismatch = max(mismatch, float(xp.abs(packed[:, xp.asarray(diagonal)].imag).max()))
        if not mismatch <= _HERMITIAN_TOLERANCE * largest:     # catches nan too
            raise ValueError(f'the derivative matrices are not Hermitian: |B - B^H| up to {mismatch:.3g} for entries up '
                             f'to {largest:.3g}')
        self._derivatives = packed.reshape(-1, self.n_variables)

        pair_of = np.empty((self.n_bands, self.n_bands), dtype=np.int64)   # (i, j) -> stored pair, both triangles
        pair_of[rows, columns] = pair_of[columns, rows] = np.arange(n_pairs)
        self._pair_of = xp.asarray(pair_of)
        self._is_lower = xp.asarray(np.tri(self.n_bands, k=-1, dtype=bool))
        self._rows, self._columns, self._diagonal = (xp.asarray(index) for index in (rows, columns, diagonal))
        self._pair_factor = xp.asarray(np.where(rows == columns, 1.0, 2.0))   # f_ij of the header

        if k_weights is None:
            self._weights = xp.ones((self.n_k, 1))
        else:
            weights = self._array(k_weights, np.float64)
            if weights.shape != (self.n_k,) or not bool((xp.isfinite(weights) & (weights > 0.0)).all()):
                raise ValueError(f'k_weights must be {self.n_k} finite numbers > 0')
            self._weights = weights[:, None]
        # constant part of H_k: the levels, later the corrections and the shift of the origin
        self._constant = xp.zeros((self.n_k, self.n_bands, self.n_bands), dtype=self._matrix_dtype)
        index = xp.arange(self.n_bands)
        self._constant[:, index, index] = levels
        lowest_upper, highest_lower = self._hard_edges(levels)
        self.scale = 0.5 * (lowest_upper + highest_lower)   # level that temperatures are relative to; never changes
        if not self.scale > 0.0:
            raise ValueError(f'a relative gap needs levels whose middle of the gap is > 0, got {self.scale:.3g}')

    # ---- helpers

    def _array(self, values, dtype):
        """values (host or device) on the backend of the model."""
        return np.asarray(to_host(values), dtype=dtype) if self.xp is np else self.xp.asarray(values, dtype=dtype)

    def _check_levels(self, levels, what):
        if levels.shape != (self.n_k, self.n_bands):
            raise ValueError(f'{what} must have the shape {(self.n_k, self.n_bands)}, got {levels.shape}')
        if not bool(self.xp.isfinite(levels).all()):
            raise ValueError(f'{what} have non-finite entries')
        if bool((levels[:, 1:] < levels[:, :-1]).any()):
            raise ValueError(f'{what} must be ascending at every Bloch vector')

    def _shift(self, z):
        """sum_d z_d B_kd as full Hermitian matrices (nk, m, m) in double precision."""
        z = self._array(z, self._pair_dtype)
        if z.shape != (self.n_variables,):
            raise ValueError(f'z must have the shape {(self.n_variables,)}, got {z.shape}')
        pairs = self._derivatives.dot(z).reshape(self.n_k, -1).astype(self._matrix_dtype)
        if not self.is_complex:
            return pairs[:, self._pair_of]
        pairs[:, self._diagonal] = pairs[:, self._diagonal].real
        full = pairs[:, self._pair_of]
        return self.xp.where(self._is_lower, full.conj(), full)

    def _matrices(self, z):
        return self._constant + self._shift(z)

    def _hard_edges(self, levels):
        """(u, l) = (lowest upper, highest lower level) over all k as floats (one transfer)."""
        edges = self.xp.stack([levels[:, self.n_below:].min(), levels[:, :self.n_below].max()])
        return tuple(to_host(edges).tolist())

    @staticmethod
    def _relative_gap(u, l):
        if not u + l > 0.0:
            raise ValueError(f'the middle of the gap of the model is {0.5 * (u + l):.3g}, not > 0: the step is far '
                             'outside the range of first derivatives (smaller radius)')
        return 2.0 * (u - l) / (u + l)

    # ---- the model

    def levels(self, z):
        """The m levels (nk, m) at z, ascending per Bloch vector."""
        return self.xp.linalg.eigvalsh(self._matrices(z))

    def gap(self, z) -> float:
        """Relative gap 2 (u - l) / (u + l) over all k at z; negative where the two groups of bands overlap."""
        return self._relative_gap(*self._hard_edges(self.levels(z)))

    def soft_gap(self, z, temperature):
        """(value, gradient (nd,) float64) of the soft relative gap at z (module header); temperature > 0 relative to
        `scale`, the middle of the gap at the first origin."""
        if not (math.isfinite(temperature) and temperature > 0.0):
            raise ValueError(f'the temperature must be > 0, got {temperature!r}')
        xp, width = self.xp, float(temperature) * self.scale
        levels, vectors = xp.linalg.eigh(self._matrices(z))
        lower, upper = levels[:, :self.n_below], levels[:, self.n_below:]
        highest, lowest = lower.max(), upper.min()
        lower_share = self._weights * xp.exp((lower - highest) / width)
        upper_share = self._weights * xp.exp((lowest - upper) / width)
        highest, lowest, lower_sum, upper_sum = to_host(
            xp.stack([highest, lowest, lower_share.sum(), upper_share.sum()])).tolist()
        l, u = highest + width * math.log(lower_sum), lowest - width * math.log(upper_sum)
        value = self._relative_gap(u, l)
        slope = 4.0 / (u + l) ** 2
        by_level = xp.concatenate([lower_share * (-slope * u / lower_sum), upper_share * (slope * l / upper_sum)], axis=1)
        density = xp.matmul(vectors * by_level[:, None, :], vectors.conj().swapaxes(-1, -2))     # P_k
        pairs = density[:, self._rows, self._columns].conj() * self._pair_factor
        gradient = pairs.reshape(-1).astype(self._pair_dtype).dot(self._derivatives)
        return value, gradient.real.astype(np.float64)

    def correct(self, z, true_levels):
        """Make the model exact at z: true_levels (nk, m) are the true bands of that design, ascending. Corrections add
        up, so only the last corrected z is exact."""
        true_levels = self._array(true_levels, np.float64)
        self._check_levels(true_levels, 'true_levels')
        levels, vectors = self.xp.linalg.eigh(self._matrices(z))
        self._constant += self.xp.matmul(vectors * (true_levels - levels)[:, None, :],
                                         vectors.conj().swapaxes(-1, -2))

    def shift_origin(self, z):
        """Count z from here on: H(z_new) = H(z + z_new). The derivatives stay those of the first origin."""
        self._constant += self._shift(z)

    def best_step(self, radius, lower=None, upper=None, *, temperatures=TEMPERATURES, mean_weights=None,
                  tolerance=1e-7, max_iterations=120) -> GapStep:
        """The z that maximises the gap of the model inside |z|_2 <= radius and lower <= z <= upper (numbers or (nd,)
        arrays, changes from the origin: bound - design; None: no bound). mean_weights (nd,) >= 0, e.g. the volumes of
        the variables, keeps their weighted mean: sum_d a_d z_d = 0. temperatures decrease, relative to `scale`; each
        stops after max_iterations or two gains of the soft gap below tolerance. z = 0 must be allowed. The best
        temperature end by the gap itself is returned, or z = 0 when none beats it."""
        temperatures = tuple(float(value) for value in temperatures)
        if not temperatures or any(b >= a for a, b in zip(temperatures, temperatures[1:])):
            raise ValueError(f'temperatures must be decreasing, got {temperatures}')
        region = _FeasibleSet(self.n_variables, radius, lower, upper, mean_weights)
        z = best = np.zeros(self.n_variables)
        gap = start_gap = self.gap(z)
        iterations = evaluations = 0
        for temperature in temperatures:
            def negative_gap(point):
                value, gradient = self.soft_gap(point, temperature)
                return -value, -to_host(gradient)
            z, new_iterations, new_evaluations = _minimise(negative_gap, region, z, tolerance, max_iterations)
            iterations, evaluations = iterations + new_iterations, evaluations + new_evaluations
            new_gap = self.gap(z)
            if new_gap > gap:
                best, gap = z, new_gap
        return GapStep(self._array(best, np.float64), gap, start_gap, iterations, evaluations)


def accept(predicted, actual, radius, step_length=None):
    """(accepted, new radius) of a trust-region step. predicted, actual: the gain of the relative gap by the model
    (GapStep.gap - start_gap) and by the true bands. Accepted when actual >= ACCEPT_RATIO predicted; the radius shrinks
    to 0.4 below POOR_RATIO and grows by 1.5 above GOOD_RATIO, there only if step_length (|z|, None: unknown, taken as
    the radius) reached 80 % of it. predicted = 0 (the model finds nothing better) is rejected with a smaller radius:
    the caller stops at its smallest radius."""
    if not (math.isfinite(predicted) and math.isfinite(actual) and predicted >= 0.0):
        raise ValueError(f'accept needs a finite predicted gain >= 0 and a finite actual gain, got {predicted!r}, '
                         f'{actual!r}')
    if not (math.isfinite(radius) and radius > 0.0):
        raise ValueError(f'the trust radius must be > 0, got {radius!r}')
    if predicted == 0.0 or actual < POOR_RATIO * predicted:
        return bool(predicted > 0.0 and actual >= ACCEPT_RATIO * predicted), _SHRINK * radius
    used = step_length is None or step_length >= _RADIUS_USED * radius
    return True, (_GROW * radius if used and actual > GOOD_RATIO * predicted else radius)


class _FeasibleSet:
    """{|z| <= radius, lower <= z <= upper, a . z = 0} with its Euclidean projection (module header; host numpy)."""

    def __init__(self, n, radius, lower, upper, mean_weights):
        self.radius = float(radius)
        if not (math.isfinite(self.radius) and self.radius > 0.0):
            raise ValueError(f'the trust radius must be > 0, got {radius!r}')
        self.boxed = lower is not None or upper is not None
        # |z_i| <= radius holds in the ball anyway: every bound is finite without changing the set
        slack = _BOUND_TOLERANCE * self.radius
        self.lower = self._bound(n, -np.inf if lower is None else lower, 'lower')
        self.upper = self._bound(n, np.inf if upper is None else upper, 'upper')
        if not (np.all(self.lower <= slack) and np.all(self.upper >= -slack)):
            raise ValueError('best_step: the bounds must allow z = 0 (lower <= 0 <= upper: give bound - design)')
        self.lower = np.clip(self.lower, -self.radius, 0.0)
        self.upper = np.clip(self.upper, 0.0, self.radius)
        self.a = None
        if mean_weights is not None:
            a = np.array(to_host(mean_weights), dtype=np.float64)
            if a.shape != (n,) or not (np.all(np.isfinite(a)) and np.all(a >= 0.0) and a.max() > 0.0):
                raise ValueError(f'mean_weights must be {n} finite numbers >= 0, not all 0')
            self.a = a / a.max()
            self._a_square = self.a ** 2
            self._counted = self.a > 0.0
            self._plane_tolerance = _PROJECTION_TOLERANCE * float(self.a @ np.maximum(self.upper, -self.lower))

    @staticmethod
    def _bound(n, values, what):
        values = np.asarray(to_host(values), dtype=np.float64)
        if values.shape not in ((), (n,)):
            raise ValueError(f'{what} must be a number or have the shape {(n,)}, got {values.shape}')
        return np.broadcast_to(values, (n,))

    def project(self, y):
        """The point of the set nearest to y (a new array)."""
        if not self.boxed:
            z = y.copy() if self.a is None else y - self.a * (float(self.a @ y) / float(self._a_square.sum()))
            return self._shrunk(z)
        z, nu = self._box_and_plane(y, 0.0)
        excess = float(np.linalg.norm(z)) - self.radius
        if excess <= 0.0:
            return z
        # |z(t)| = radius for z(t) = clip(t y - nu(t) a): regula falsi (Illinois) on (0, 1)
        low, f_low, high, f_high, last = 0.0, -self.radius, 1.0, excess, 0
        for _ in range(200):
            t = (low * f_high - high * f_low) / (f_high - f_low)
            z, nu = self._box_and_plane(t * y, nu)
            excess = float(np.linalg.norm(z)) - self.radius
            if abs(excess) <= _PROJECTION_TOLERANCE * self.radius or high - low <= 1e-15 * high:
                return self._shrunk(z)
            if excess > 0.0:
                high, f_high = t, excess
                f_low *= 0.5 if last > 0 else 1.0
                last = 1
            else:
                low, f_low = t, excess
                f_high *= 0.5 if last < 0 else 1.0
                last = -1
        raise RuntimeError('the projection on the trust region did not converge')

    def _shrunk(self, z):
        """z scaled into the ball; the box and the plane contain 0 and are convex, so they keep it."""
        length = float(np.linalg.norm(z))
        return z * (self.radius / length) if length > self.radius else z

    def _box_and_plane(self, v, nu):
        """(z, nu) with z = clip(v - nu a) and a . z = 0, started from the guess nu."""
        if self.a is None:
            return np.clip(v, self.lower, self.upper), nu
        a, counted = self.a, self._counted
        # left of every kink all counted z are at their upper, right of every kink at their lower bound: the root is
        # between them because 0 lies in the box
        low = float(((v - self.upper)[counted] / a[counted]).min())
        high = float(((v - self.lower)[counted] / a[counted]).max())
        nu = min(max(nu, low), high)
        for iteration in range(300):
            free = v - nu * a
            z = np.clip(free, self.lower, self.upper)
            sum_z = float(a @ z)
            if abs(sum_z) <= self._plane_tolerance:
                return z, nu
            if sum_z > 0.0:
                low = nu
            else:
                high = nu
            middle = 0.5 * (low + high)
            if not low < middle < high:       # neighbouring numbers: as exact as float64 gets for this v
                return z, nu
            slope = float(self._a_square @ (free == z))
            newton = nu + sum_z / slope if slope > 0.0 else middle
            nu = newton if iteration < 30 and low < newton < high else middle   # 30: then bisection, which always ends
        raise RuntimeError('the projection on the fixed mean did not converge')


def _minimise(function, region, z, tolerance, max_iterations):
    """(z, iterations, evaluations): projected quasi-Newton descent (module header) of function(z) -> (value, gradient)
    over region from the feasible z."""
    value, gradient = function(z)
    evaluations, iterations, small_gains, pairs = 1, 0, 0, []
    while iterations < max_iterations:
        iterations += 1
        direction = _quasi_newton_direction(z, gradient, pairs, region)
        expected = float(gradient @ direction)
        share, moved = 1.0, False
        if expected < 0.0:
            for _ in range(_LINE_SEARCH_STEPS):
                trial = z + share * direction
                trial_value, trial_gradient = function(trial)
                evaluations += 1
                moved = trial_value <= value + _ARMIJO * share * expected
                if moved:
                    break
                # minimum of the parabola through value, slope and trial value (its curvature is > 0 here)
                parabola = -0.5 * expected * share ** 2 / (trial_value - value - expected * share)
                share = min(max(parabola, 0.1 * share), 0.5 * share)
        if not moved:
            if not pairs:
                break              # not even the gradient direction gains: stationary, or down to round-off
            pairs.clear()
            continue
        step, change, gain = trial - z, trial_gradient - gradient, value - trial_value
        z, value, gradient = trial, trial_value, trial_gradient
        length = float(np.linalg.norm(step))
        if float(step @ change) > _CURVATURE_SHARE * length * float(np.linalg.norm(change)):
            pairs.append((step / length, change / length))     # unit steps keep the small matrices well scaled
            del pairs[:-min(_MEMORY, z.size)]
        small_gains = small_gains + 1 if gain < tolerance else 0
        if small_gains == 2:
            break
    return region.project(z), iterations, evaluations


def _quasi_newton_direction(z, gradient, pairs, region):
    """d with z + d in region that lowers the quadratic gradient . d + d . A d / 2, A the L-BFGS matrix of the pairs
    (s, y) in compact form (Byrd, Nocedal, Schnabel, Math. Program. 63, 129, 1994): A = sigma - W^T M^-1 W with
    W = [sigma S; Y] and M = [[sigma S S^T, L], [L^T, -D]], L the part of S Y^T below its diagonal D. Without pairs the
    projected gradient step of the length of the radius."""
    length = float(np.linalg.norm(gradient))
    if length == 0.0:
        return np.zeros_like(z)
    steepest = region.project(z - gradient * (region.radius / length)) - z
    if not pairs:
        return steepest
    s, y = (np.stack(rows) for rows in zip(*pairs))
    products = s @ y.T
    sigma = float(y[-1] @ y[-1]) / float(products[-1, -1])
    below = np.tril(products, -1)
    middle = np.linalg.inv(np.block([[sigma * (s @ s.T), below], [below.T, -np.diag(np.diag(products))]]))
    rows = np.concatenate([sigma * s, y])
    point, slope, step_length, first = z.copy(), gradient.copy(), 1.0 / sigma, None
    for _ in range(_MODEL_STEPS):
        d = region.project(point - step_length * slope) - point
        expected = float(slope @ d)
        first = expected if first is None else first
        if expected >= _MODEL_TOLERANCE * first:     # both are < 0 while there is something to gain
            break
        product = sigma * d - (middle @ (rows @ d)) @ rows
        curvature = float(d @ product)
        if not curvature > 0.0:                      # round-off in M: the pairs are useless
            return steepest
        share = min(1.0, -expected / curvature)
        point += share * d
        slope += share * product
        step_length = float(d @ d) / curvature
    return point - z
