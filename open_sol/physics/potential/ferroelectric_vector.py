"""Isotropic vector ferroelectric hysteresis of electric_currents_transient (setting ferroelectric_model 'vector'): the
forward vector electric Jiles-Atherton model, the vector form of magnetic.vector_hysteresis (J. V. Leite et al., IEEE
Trans. Magn. 40 (2004) 1769, with the irreversible law of A. Bergqvist, IEEE Trans. Magn. 32 (1996) 4213) with E for H
and P for M, driven forward by E (the solver's variable), vectorised over material points. In vectors (Ee, P, Pirr, Pan
of c = 2 or 3 components):
    Ee = E + alpha P,  Pan = Ps L(|Ee| / a) Ee / |Ee|,
    dPan / dEe = (Ps / a) [L'(x) e e^T + (L(x) / x) (I - e e^T)],  x = |Ee| / a, e = Ee / |Ee|  (Ps / (3 a) I at 0),
    dPirr / dEe = chi chi^T / (k |chi|),  chi = Pan - Pirr  (0 when chi . dE <= 0),
    X = (1 - c) dPirr / dEe + c dPan / dEe  (= dP / dEe, symmetric positive semi-definite),
    dP / dE = (I - alpha X)^-1 X,  dPirr = dPirr / dEe (dE + alpha dP).
The pinning term is active where the gap chi has a positive part along the increment's direction dE (the direction of
the input, as the magnetic vector model takes that of dB): along one axis that is the scalar model's (Pan - Pirr) dE >
0, and since dEe = (I - alpha X)^-1 dE it is the sign of chi . dEe up to the mean-field feedback, without making the
activity implicit. dP / dE is a function of the symmetric X (the same eigenvectors, eigenvalues lambda / (1 - alpha
lambda) >= 0 under the parameter rules of fields_transient.ferro_parameter_problems, which hold for the largest
eigenvalue of X as derived there), so it is symmetric positive semi-definite; it is computed through the adjugate of
I - alpha X and its symmetric part is kept (the product rounds), so the Newton tangent stays one real LDL^T; the
residual uses the integrated P (exact).
Integrated like ferroelectric.ElectricJilesAtherton: explicit Euler along the straight path from the committed E to
the new one, in full sub-increments of |dE| <= SUBSTEP_FRACTION min(a, k) of the path length plus one remainder (P(E)
continuous); more than MAX_SUBSTEPS raises FerroSubstepError (the solver retakes the step shorter). A sub-increment
closes at most |dEe| / k <= SUBSTEP_FRACTION / (1 - MAX_FERRO_FEEDBACK) = 2 % of the gap (sub-increments shorten as 1 -
feedback above MAX_FERRO_FEEDBACK; Pirr moves to a convex combination of itself and Pan), so the magnetic inverse
model's limiter of the part across the path is not needed here. Along one fixed axis every matrix is diagonal and the
model is ElectricJilesAtherton exactly (round-off; self-test currents_transient_ferroelectric_vector_model); for
rotating fields it is rotationally invariant (a field of constant magnitude rotating slowly settles to a constant |P|
lagging E), which the component model is not.
The tangent: dP / dE of the last sub-increment, the exact derivative along the path direction; across it (turning E
turns the whole path) it is only the local tensor (the magnetic inverse model takes central differences of the
integrated path there; here Newton keeps the cheaper tensor and the line search, so a step of a turning field may need
a few more iterations). The first iteration of a step takes upper_slope: the pinning term active along the gap
whatever the direction (the largest dP / dE in the PSD order). Host numpy (the sub-increments as a numba twin,
'potential.ferroelectric_vector_jiles_atherton')."""
import numpy as np

from .ferroelectric import _SINH_LIMIT, _SMALL_ARGUMENT, ElectricJilesAtherton, FerroState, ferro_langevin


def _langevin_ratio(x):
    """L(x) / x of an array (x >= 0), the series 1 / 3 - x^2 / 45 near 0."""
    small = x < _SMALL_ARGUMENT
    safe = np.where(small, 1.0, x)
    return np.where(small, 1.0 / 3.0 - x * x / 45.0, (1.0 / np.tanh(safe) - 1.0 / safe) / safe)


def _feedback_solve(mixed, alpha):
    """(I - alpha X)^-1 X (n, c, c) of symmetric X = mixed (n, c, c), alpha (n, 1), through the adjugate of the 2 x 2 /
    3 x 3 matrix written out (no stacked solves), symmetrised (the exact product is symmetric: a function of X)."""
    matrix = -alpha[:, :, None] * mixed
    size = mixed.shape[1]
    matrix[:, np.arange(size), np.arange(size)] += 1.0
    entries = [[matrix[:, i, j] for j in range(size)] for i in range(size)]
    if size == 2:
        (m00, m01), (m10, m11) = entries
        adjugate = np.stack((np.stack((m11, -m01), axis=1), np.stack((-m10, m00), axis=1)), axis=1)
        determinant = m00 * m11 - m01 * m10
    else:
        (m00, m01, m02), (m10, m11, m12), (m20, m21, m22) = entries
        c00, c01, c02 = m11 * m22 - m12 * m21, m02 * m21 - m01 * m22, m01 * m12 - m02 * m11
        c10, c11, c12 = m12 * m20 - m10 * m22, m00 * m22 - m02 * m20, m02 * m10 - m00 * m12
        c20, c21, c22 = m10 * m21 - m11 * m20, m01 * m20 - m00 * m21, m00 * m11 - m01 * m10
        adjugate = np.stack((np.stack((c00, c01, c02), axis=1), np.stack((c10, c11, c12), axis=1),
                             np.stack((c20, c21, c22), axis=1)), axis=1)
        determinant = m00 * c00 + m01 * c10 + m02 * c20
    slope = np.einsum('nij,njk->nik', adjugate, mixed) / determinant[:, None, None]
    return 0.5 * (slope + np.swapaxes(slope, 1, 2))


def _slopes(ps, a, k, c, alpha, E, P, Pirr, direction, upper=False) -> tuple:
    """(dP / dE (n, c, c), dPirr / dEe (n, c, c)) at a state for increments along the unit `direction` (n, c)
    (parameters as (n, 1) columns); upper: the pinning term active wherever the gap is not 0 (upper_slope)."""
    effective = E + alpha * P
    norm = np.sqrt(np.einsum('nc,nc->n', effective, effective))
    x = norm / a[:, 0]
    value, slope = ferro_langevin(x)
    ratio = _langevin_ratio(x)
    unit = effective / np.where(norm > 0.0, norm, 1.0)[:, None]   # 0 at Ee = 0 (the slope is isotropic there)
    outer = unit[:, :, None] * unit[:, None, :]
    anhysteretic = (ps / a)[:, :, None] * (slope[:, None, None] * outer
                                           + ratio[:, None, None] * (np.eye(E.shape[1]) - outer))
    gap = ps * value[:, None] * unit - Pirr
    size = np.sqrt(np.einsum('nc,nc->n', gap, gap))
    active = size > 0.0
    if not upper:
        active &= np.einsum('nc,nc->n', gap, direction) > 0.0
    scale = np.where(active, 1.0 / (k[:, 0] * np.where(size > 0.0, size, 1.0)), 0.0)
    irreversible = scale[:, None, None] * gap[:, :, None] * gap[:, None, :]
    mixed = (1.0 - c)[:, :, None] * irreversible + c[:, :, None] * anhysteretic
    return _feedback_solve(mixed, alpha), irreversible


def _integrate_host(ps, a, k, c, alpha, largest_increment, start_E, distance, direction, P, Pirr, last_slope):
    """Explicit Euler over the path length `distance` (n,) along the unit `direction` (n, c) from start_E: P, Pirr
    (n, c) advance in place, last_slope (n, c, c) gets dP / dE of each row's last sub-increment. Full sub-increments,
    then the remainder (ferroelectric._integrate_host): P(E) continuous. Every pass runs all rows (the largest count);
    the numba form each row's own count."""
    limit = largest_increment[:, 0]
    travelled = np.zeros_like(distance)
    for index in range(max(int(np.ceil(np.max(distance / limit, initial=0.0))), 1)):
        field = start_E + direction * travelled[:, None]
        slope, irreversible = _slopes(ps, a, k, c, alpha, field, P, Pirr, direction)
        np.copyto(last_slope, slope, where=((travelled < distance) | (index == 0))[:, None, None])
        reached = np.minimum(distance, (index + 1) * limit)
        increment = direction * (reached - travelled)[:, None]
        travelled = reached
        dP = np.einsum('nij,nj->ni', slope, increment)
        Pirr += np.einsum('nij,nj->ni', irreversible, increment + alpha * dP)
        P += dP


def _integrate_numba(numba):
    """_integrate_host per row (its arguments and arithmetic: _slopes and _feedback_solve written out), rows in
    parallel."""
    @numba.njit(parallel=True, cache=True)
    def integrate(ps, a, k, c, alpha, largest_increment, start_E, distance, direction, P, Pirr, last_slope):
        size = start_E.shape[1]
        for prange_row in numba.prange(distance.shape[0]):
            row = np.int64(prange_row)
            row_ps, row_a, row_k, row_c, row_alpha = ps[row, 0], a[row, 0], k[row, 0], c[row, 0], alpha[row, 0]
            limit, total = largest_increment[row, 0], distance[row]
            unit, gap, increment, change = np.empty(size), np.empty(size), np.empty(size), np.empty(size)
            mixed, matrix = np.empty((size, size)), np.empty((size, size))
            adjugate, slope, irreversible = np.empty((size, size)), np.empty((size, size)), np.empty((size, size))
            travelled = 0.0
            index = 0
            while index == 0 or travelled < total:
                norm = 0.0
                for i in range(size):
                    unit[i] = start_E[row, i] + direction[row, i] * travelled + row_alpha * P[row, i]
                    norm += unit[i] * unit[i]
                norm = np.sqrt(norm)
                x = norm / row_a
                if x < _SMALL_ARGUMENT:
                    value, derivative = x / 3.0 - x ** 3 / 45.0, 1.0 / 3.0 - x * x / 15.0
                    ratio = 1.0 / 3.0 - x * x / 45.0
                else:
                    hyperbolic = np.sinh(min(x, _SINH_LIMIT))
                    value = 1.0 / np.tanh(x) - 1.0 / x
                    derivative = 1.0 / (x * x) - 1.0 / (hyperbolic * hyperbolic)
                    ratio = value / x
                if norm > 0.0:
                    for i in range(size):
                        unit[i] /= norm
                gap_size = projection = 0.0
                for i in range(size):
                    gap[i] = row_ps * value * unit[i] - Pirr[row, i]
                    gap_size += gap[i] * gap[i]
                    projection += gap[i] * direction[row, i]
                gap_size = np.sqrt(gap_size)
                scale = 1.0 / (row_k * gap_size) if projection > 0.0 and gap_size > 0.0 else 0.0
                susceptibility = row_ps / row_a
                for i in range(size):
                    for j in range(size):
                        outer = unit[i] * unit[j]
                        identity = 1.0 if i == j else 0.0
                        irreversible[i, j] = scale * gap[i] * gap[j]
                        mixed[i, j] = ((1.0 - row_c) * irreversible[i, j]
                                       + row_c * (susceptibility * (derivative * outer + ratio * (identity - outer))))
                        matrix[i, j] = identity - row_alpha * mixed[i, j]
                # _feedback_solve: the adjugate of I - alpha X
                if size == 2:
                    adjugate[0, 0], adjugate[0, 1] = matrix[1, 1], -matrix[0, 1]
                    adjugate[1, 0], adjugate[1, 1] = -matrix[1, 0], matrix[0, 0]
                    determinant = matrix[0, 0] * matrix[1, 1] - matrix[0, 1] * matrix[1, 0]
                else:
                    for i in range(3):
                        for j in range(3):   # cofactor of matrix[j, i]
                            r0, r1 = (j + 1) % 3, (j + 2) % 3
                            c0, c1 = (i + 1) % 3, (i + 2) % 3
                            adjugate[i, j] = matrix[r0, c0] * matrix[r1, c1] - matrix[r0, c1] * matrix[r1, c0]
                    determinant = (matrix[0, 0] * adjugate[0, 0] + matrix[0, 1] * adjugate[1, 0]
                                   + matrix[0, 2] * adjugate[2, 0])
                for i in range(size):
                    for j in range(size):
                        product = 0.0
                        for m in range(size):
                            product += adjugate[i, m] * mixed[m, j]
                        slope[i, j] = product / determinant
                for i in range(size):
                    for j in range(i + 1, size):
                        symmetric = 0.5 * (slope[i, j] + slope[j, i])
                        slope[i, j] = symmetric
                        slope[j, i] = symmetric
                index += 1
                reached = min(total, index * limit)
                for i in range(size):
                    increment[i] = direction[row, i] * (reached - travelled)
                travelled = reached
                for i in range(size):
                    change[i] = 0.0
                    for j in range(size):
                        change[i] += slope[i, j] * increment[j]
                for i in range(size):
                    for j in range(size):
                        Pirr[row, i] += irreversible[i, j] * (increment[j] + row_alpha * change[j])
                for i in range(size):
                    P[row, i] += change[i]
            for i in range(size):
                for j in range(size):
                    last_slope[row, i, j] = slope[i, j]
    return integrate


class VectorElectricJilesAtherton(ElectricJilesAtherton):
    """Isotropic vector forward electric Jiles-Atherton model of n material points (module header; parameters and
    their rules as ElectricJilesAtherton); stateless: evaluate(state, E) -> (P (n, c), dP / dE (n, c, c) symmetric,
    trial FerroState), upper_slope -> (n, c, c). FerroState.direction holds the unit direction of the last E increment
    per point (0 before the first)."""

    kind = 'vector'
    _TWIN = ('potential.ferroelectric_vector_jiles_atherton', _integrate_host, _integrate_numba)
    _PASS_COST = 4   # the d x d tensors and the adjugate per value

    def virgin(self) -> FerroState:
        """The unpoled state: E = P = Pirr = 0, no last direction."""
        zeros = np.zeros((self.size, self.components))
        return FerroState(zeros, zeros.copy(), zeros.copy(), zeros.copy())

    def _path_arguments(self, state: FerroState, E) -> tuple:
        """(the contiguous _integrate_host arguments of the straight path from `state` to E (outputs: copies of the
        state's P and Pirr, an empty last slope), its numpy passes); FerroSubstepError (_passes)."""
        E = self._field(state, E)
        change = E - state.E
        distance = np.sqrt(np.einsum('nc,nc->n', change, change))
        moved = distance > 0.0
        direction = np.where(moved[:, None], change / np.where(moved, distance, 1.0)[:, None], state.direction)
        passes = self._passes(np.max(distance / self.largest_increment[:, 0], initial=0.0), distance)
        inputs = (self.ps, self.a, self.k, self.c, self.alpha, self.largest_increment, state.E, distance, direction)
        outputs = (state.P.copy(), state.Pirr.copy(), np.empty(change.shape + change.shape[1:]))
        return (*(np.ascontiguousarray(value) for value in inputs), *outputs), passes

    def upper_slope(self, state: FerroState) -> np.ndarray:
        """dP / dE (n, c, c) at a state with the pinning term active along the gap whatever the direction (the
        largest slope in the PSD order: X is largest and lambda / (1 - alpha lambda) rises): the first Newton tangent
        of a step (module header)."""
        return _slopes(self.ps, self.a, self.k, self.c, self.alpha, state.E, state.P, state.Pirr, state.direction,
                       upper=True)[0]
