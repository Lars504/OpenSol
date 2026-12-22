"""Vector Jiles-Atherton hysteresis with B as the input (the inverse vector model of J. V. Leite, N. Sadowski, P.
Kuo-Peng, N. J. Batistela, J. P. A. Bastos, A. A. de Espindola, IEEE Trans. Magn. 40 (2004) 1769, with the vector
irreversible law of A. Bergqvist, IEEE Trans. Magn. 32 (1996) 4213), vectorised over rows (elements or rule points).
In vectors (He, M, Mirr, Man of c = 2 or 3 components):
    He = H + alpha M,  Man = Ms L(|He| / a) He / |He|,
    dMan / dHe = (Ms / a) [L'(x) e e^T + (L(x) / x) (I - e e^T)],  x = |He| / a, e = He / |He|  (Ms / (3 a) I at 0),
    dMirr / dBe = chi chi^T / (mu0 k |chi|),  chi = Man - Mirr  (0 when chi . dB <= 0),
    X = (1 - c) dMirr / dBe + c dMan / dHe / mu0  (symmetric, positive semi-definite),
    dM / dB = (I + mu0 (1 - alpha) X)^-1 X,  dBe = dB - mu0 (1 - alpha) dM,  H = B / mu0 - M.
Across the direction of dB (B fixed there) the gap closes kappa s per sub-increment (s = chi . dBe / (mu0 k |chi|),
kappa: _slopes); explicit Euler flips it past kappa s = 1 and grows it past 2 (in saturation round-off turns into a
transverse H), so there that part is limited to closing; the tangent of such a sub-increment is not symmetric before
the symmetrisation below.
Along one axis every matrix is diagonal and the model is hysteresis.JilesAtherton exactly (its x component; the
self-test magnetic_transient_3d_vector_ja_uniaxial checks it); for rotating fields it gives the rotational loss the
component-wise model misses. Integrated like hysteresis.JilesAtherton: explicit Euler along the straight path from the
accepted B to the new one, in full sub-increments of MAX_SUBSTEP_FRACTION mu0 Ms (path length) plus one remainder, so
H(B) is continuous; more than MAX_SUBSTEPS raises. The tangent: along the path direction d, I / mu0 - dM / dB of the
last sub-increment (the exact derivative of H(B) along d); across d central differences of the integrated H(B)
(turning B turns the whole path, so the last sub-increment's slope there, the reversible part only, is ~1 / c too
stiff and Newton crawls); symmetrised. Host only: the sub-increments run as a host twin (numba, each row its own count;
numpy in short runs)."""
import sys

import numpy as np

from ...core.constants import MU0
from ...core.kernels import host_twin
from ...core.model_check import STRICT
from .hysteresis import (_COLD_VALUES, _PASS_OVERHEAD_VALUES, _SINH_LIMIT, _SMALL_ARGUMENT, MAX_SUBSTEP_FRACTION,
                         MAX_SUBSTEPS, JAState, JilesAtherton, langevin)

_PASS_COST = 3   # a numpy pass of this law in passes of the component-wise one (the stacked solves; _COLD_VALUES)


def _langevin_ratio(x):
    """L(x) / x of an array (x >= 0), the series 1 / 3 - x^2 / 45 near 0."""
    small = x < _SMALL_ARGUMENT
    safe = np.where(small, 1.0, x)
    return np.where(small, 1.0 / 3.0 - x * x / 45.0, (1.0 / np.tanh(safe) - 1.0 / safe) / safe)


TURN_STEP = 1e-4   # central-difference step across the path / max(path length, one full sub-increment)


def _across_directions(direction):
    """c - 1 orthonormal unit vectors (n, c) across each row's unit direction (n, c) (2: its normal, 3: two crosses with
    the axis least along it); rows of zero direction get unit vectors too (their results are dropped)."""
    if direction.shape[1] == 2:
        normal = np.stack((-direction[:, 1], direction[:, 0]), axis=1)
        return [np.where(np.any(normal != 0.0, axis=1)[:, None], normal, np.array([1.0, 0.0]))]
    axis = np.eye(3)[np.argmin(np.abs(direction), axis=1)]
    first = np.cross(direction, axis)
    size = np.sqrt(np.einsum('nc,nc->n', first, first))
    first = np.where((size > 0.0)[:, None], first / np.where(size > 0.0, size, 1.0)[:, None], np.array([1.0, 0, 0]))
    second = np.cross(direction, first)
    size = np.sqrt(np.einsum('nc,nc->n', second, second))
    second = np.where((size > 0.0)[:, None], second / np.where(size > 0.0, size, 1.0)[:, None],
                      np.array([0.0, 1.0, 0.0]))
    return [first, second]


def _symmetrised(matrices):
    return 0.5 * (matrices + np.swapaxes(matrices, -1, -2))


def _anhysteretic(ms, a, alpha, H, M) -> tuple:
    """(Man (n, c), dMan / dHe (n, c, c), transverse susceptibility Ms L(x) / (x a) (n,)) at a state (parameters as
    (n, 1) columns)."""
    effective = H + alpha * M
    norm = np.sqrt(np.einsum('nc,nc->n', effective, effective))
    x = norm / a[:, 0]
    value, slope = langevin(x)
    ratio = _langevin_ratio(x)
    unit = effective / np.where(norm > 0.0, norm, 1.0)[:, None]   # 0 at He = 0 (the slope is isotropic there)
    outer = unit[:, :, None] * unit[:, None, :]
    jacobian = (ms / a)[:, :, None] * (slope[:, None, None] * outer
                                       + ratio[:, None, None] * (np.eye(H.shape[1]) - outer))
    return ms * value[:, None] * unit, jacobian, (ms / a)[:, 0] * ratio


def _slopes(ms, a, k, c, alpha, H, M, Mirr, direction, increment) -> tuple:
    """(dM / dB (n, c, c), dMirr / dBe (n, c, c)) at a state for the sub-increment `increment` (n, c) of B along
    the unit `direction` (n, c). Explicit Euler closes s = chi . dBe / (mu0 k |chi|) of the gap chi per
    sub-increment. The part of chi across the direction (B fixed across) closes kappa s: moving Mirr across by d
    moves M, He and Man across, so that part changes by -kappa d, kappa = 1 + chi_t (1 - alpha) (1 - c) /
    (1 + c chi_t (1 - alpha)) (chi_t the transverse anhysteretic susceptibility); past kappa s = 1 it is limited to
    closing (else it flips sign, and grows past kappa s = 2: round-off turns into a transverse H in saturation).
    The part along the direction is the scalar model's (unchanged: along one axis chi has no part across)."""
    anhysteretic, jacobian, transverse = _anhysteretic(ms, a, alpha, H, M)
    gap = anhysteretic - Mirr
    size = np.sqrt(np.einsum('nc,nc->n', gap, gap))
    projection = np.einsum('nc,nc->n', gap, direction)
    active = (projection > 0.0) & (size > 0.0)
    scale = np.where(active, 1.0 / (MU0 * k[:, 0] * np.where(size > 0.0, size, 1.0)), 0.0)
    feedback = MU0 * (1.0 - alpha)
    identity = np.eye(H.shape[1])

    def solved(irreversible):
        mixed = (1.0 - c)[:, :, None] * irreversible + (c / MU0)[:, :, None] * jacobian
        return np.linalg.solve(identity + feedback[:, :, None] * mixed, mixed)

    irreversible = scale[:, None, None] * gap[:, :, None] * gap[:, None, :]
    slope = solved(irreversible)
    effective = increment - feedback * np.einsum('nij,nj->ni', slope, increment)
    coupled = transverse * (1.0 - alpha[:, 0])
    stiffness = 1.0 + coupled * (1.0 - c[:, 0]) / (1.0 + c[:, 0] * coupled)
    closed = stiffness * scale * np.einsum('nc,nc->n', gap, effective)   # kappa s of each row
    along = projection[:, None] * direction
    across = gap - along
    limited = closed > 1.0
    if not (limited & np.any(across != 0.0, axis=1)).any():
        return slope, irreversible
    weight = np.where(limited, 1.0 / np.where(limited, closed, 1.0), 1.0)
    irreversible = scale[:, None, None] * (along + weight[:, None] * across)[:, :, None] * gap[:, None, :]
    return solved(irreversible), irreversible


def _integrate_host(ms, a, k, c, alpha, largest_increment, start_B, distance, direction, H, M, Mirr, last_slope):
    """Explicit Euler over the path length `distance` (n,) along the unit `direction` (n, c) from start_B: H, M, Mirr
    (n, c) advance in place, last_slope (n, c, c) gets dM / dB of each row's last sub-increment. Full sub-increments,
    then the remainder (hysteresis._integrate_host): H(B) continuous. Every pass runs all rows (the largest count);
    the numba form each row's own count."""
    feedback = MU0 * (1.0 - alpha)
    limit = largest_increment[:, 0]
    travelled = np.zeros_like(distance)
    for index in range(max(int(np.ceil(np.max(distance / limit, initial=0.0))), 1)):
        reached = np.minimum(distance, (index + 1) * limit)
        increment = direction * (reached - travelled)[:, None]
        slope, irreversible = _slopes(ms, a, k, c, alpha, H, M, Mirr, direction, increment)
        np.copyto(last_slope, slope, where=((travelled < distance) | (index == 0))[:, None, None])
        travelled = reached
        dM = np.einsum('nij,nj->ni', slope, increment)
        Mirr += np.einsum('nij,nj->ni', irreversible, increment - feedback * dM)
        M += dM
        np.subtract((start_B + direction * travelled[:, None]) / MU0, M, out=H)


def _integrate_numba(numba):
    """_integrate_host per row (its arguments and arithmetic: _anhysteretic and _slopes written out, the c x c solve by
    Gaussian elimination with row pivoting), rows in parallel."""
    @numba.njit(parallel=True, cache=True)
    def integrate(ms, a, k, c, alpha, largest_increment, start_B, distance, direction, H, M, Mirr, last_slope):
        size = start_B.shape[1]
        for prange_row in numba.prange(distance.shape[0]):
            row = np.int64(prange_row)
            row_ms, row_a, row_k, row_c, row_alpha = ms[row, 0], a[row, 0], k[row, 0], c[row, 0], alpha[row, 0]
            limit, total = largest_increment[row, 0], distance[row]
            feedback = MU0 * (1.0 - row_alpha)
            unit, gap, closing, increment, change = (np.empty(size), np.empty(size), np.empty(size), np.empty(size),
                                                     np.empty(size))
            jacobian, irreversible = np.empty((size, size)), np.empty((size, size))
            matrix, slope = np.empty((size, size)), np.empty((size, size))
            travelled = 0.0
            index = 0
            while index == 0 or travelled < total:
                # _anhysteretic
                norm = 0.0
                for i in range(size):
                    unit[i] = H[row, i] + row_alpha * M[row, i]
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
                susceptibility = row_ms / row_a
                if norm > 0.0:
                    for i in range(size):
                        unit[i] /= norm
                gap_size = projection = 0.0
                for i in range(size):
                    for j in range(size):
                        jacobian[i, j] = susceptibility * (derivative - ratio) * unit[i] * unit[j]
                    jacobian[i, i] += susceptibility * ratio
                    gap[i] = row_ms * value * unit[i] - Mirr[row, i]
                    closing[i] = gap[i]
                    gap_size += gap[i] * gap[i]
                    projection += gap[i] * direction[row, i]
                gap_size = np.sqrt(gap_size)
                scale = 1.0 / (MU0 * row_k * gap_size) if projection > 0.0 and gap_size > 0.0 else 0.0
                index += 1
                reached = min(total, index * limit)
                for i in range(size):
                    increment[i] = direction[row, i] * (reached - travelled)
                # _slopes: a second attempt only where the part of the gap across the direction is limited
                for attempt in range(2):
                    for i in range(size):   # slope holds X, then (I + feedback X)^-1 X
                        for j in range(size):
                            irreversible[i, j] = scale * closing[i] * gap[j]
                            slope[i, j] = (1.0 - row_c) * irreversible[i, j] + row_c / MU0 * jacobian[i, j]
                            matrix[i, j] = feedback * slope[i, j]
                        matrix[i, i] += 1.0
                    for column in range(size):
                        pivot = column
                        for i in range(column + 1, size):
                            if abs(matrix[i, column]) > abs(matrix[pivot, column]):
                                pivot = i
                        if pivot != column:
                            for j in range(size):
                                swapped = matrix[column, j]
                                matrix[column, j] = matrix[pivot, j]
                                matrix[pivot, j] = swapped
                                swapped = slope[column, j]
                                slope[column, j] = slope[pivot, j]
                                slope[pivot, j] = swapped
                        for i in range(column + 1, size):
                            factor = matrix[i, column] / matrix[column, column]
                            for j in range(size):
                                matrix[i, j] -= factor * matrix[column, j]
                                slope[i, j] -= factor * slope[column, j]
                    for i in range(size - 1, -1, -1):
                        for j in range(size):
                            remaining = slope[i, j]
                            for below in range(i + 1, size):
                                remaining -= matrix[i, below] * slope[below, j]
                            slope[i, j] = remaining / matrix[i, i]
                    if attempt == 1:
                        break
                    closed = 0.0   # kappa s
                    for i in range(size):
                        moved = 0.0
                        for j in range(size):
                            moved += slope[i, j] * increment[j]
                        closed += gap[i] * (increment[i] - feedback * moved)
                    coupled = susceptibility * ratio * (1.0 - row_alpha)
                    closed *= scale * (1.0 + coupled * (1.0 - row_c) / (1.0 + row_c * coupled))
                    if not closed > 1.0:
                        break
                    turned = False
                    for i in range(size):
                        along = projection * direction[row, i]
                        across = gap[i] - along
                        if across != 0.0:
                            turned = True
                        closing[i] = along + across / closed
                    if not turned:
                        break
                travelled = reached
                for i in range(size):
                    change[i] = 0.0
                    for j in range(size):
                        change[i] += slope[i, j] * increment[j]
                for i in range(size):
                    for j in range(size):
                        Mirr[row, i] += irreversible[i, j] * (increment[j] - feedback * change[j])
                    M[row, i] += change[i]
                    H[row, i] = (start_B[row, i] + direction[row, i] * travelled) / MU0 - M[row, i]
            for i in range(size):
                for j in range(size):
                    last_slope[row, i, j] = slope[i, j]
    return integrate


class VectorJilesAtherton:
    """Vector inverse Jiles-Atherton model of n rows (parameters (n,) arrays, checked by the rules of
    hysteresis.JilesAtherton) from the demagnetised state; the interface of hysteresis.JilesAtherton with matrix slopes:
    evaluate -> (H (n, c), dH / dB (n, c, c) symmetric or None, trial JAState), reversible_slope -> (n, c, c). JAState.direction
    holds the unit direction of the last B increment per row (0 before the first)."""

    def __init__(self, ms, a, k, c, alpha, label='Jiles-Atherton', components=2, check=STRICT):
        checked = JilesAtherton(ms, a, k, c, alpha, label=label, components=components, check=check)   # the rules
        self.label = label
        self.components = checked.components
        self.ms, self.a, self.k, self.c, self.alpha = checked.ms, checked.a, checked.k, checked.c, checked.alpha
        self._identity = np.eye(self.components)
        self._numpy_values = 0   # values x passes the numpy integration ran (_integrator)
        self.reset()

    def reset(self) -> None:
        """Back to the demagnetised state (B = H = M = Mirr = 0, no last direction)."""
        zeros = np.zeros((self.size, self.components))
        self.state = JAState(zeros, zeros.copy(), zeros.copy(), zeros.copy(), zeros.copy())

    @property
    def size(self) -> int:
        return self.ms.shape[0]

    def _parameters(self, rows) -> tuple:
        columns = (self.ms, self.a, self.k, self.c, self.alpha)
        return columns if rows is None else tuple(column[rows] for column in columns)

    def _start(self, rows) -> JAState:
        if rows is None:
            return self.state
        return JAState(*(value[rows] for value in (self.state.B, self.state.H, self.state.M, self.state.Mirr,
                                                   self.state.direction)))

    def evaluate(self, B, rows=None, tangent=True) -> tuple:
        """(H (n, c), dH / dB (n, c, c) symmetrised or None (tangent False), trial JAState) at flux density B (n, c)
        from the accepted state (rows: as hysteresis.JilesAtherton.evaluate). Every sub-increment stays <=
        MAX_SUBSTEP_FRACTION mu0 Ms along the path; more than MAX_SUBSTEPS of them, or a non-finite B, raises
        RuntimeError. The tangent of a row that moved: along the path direction d the last sub-increment's slope (the
        exact derivative), across d (B turned: the whole path turns) central differences of the integrated H(B) over
        c - 1 directions across d (TURN_STEP of the path length), symmetrised (the Jacobian itself is not symmetric: a
        few % after a turn); a row that did not move keeps the slope."""
        B = np.asarray(B, dtype=np.float64)
        start = self._start(rows)
        parameters = self._parameters(rows)
        if B.shape != start.B.shape:
            raise ValueError(f'{self.label}: evaluate needs B of shape {start.B.shape}, got {B.shape}')
        H, M, Mirr, direction, distance, last_slope = self._integrate(parameters, start, B)
        trial = JAState(B.copy(), H, M, Mirr, direction)
        if not tangent:
            return H, None, trial
        moved = distance > 0.0
        if not moved.any():
            return H, _symmetrised(self._identity / MU0 - last_slope), trial
        return H, self._turned_tangent(parameters, start, B, H, direction, distance, moved, last_slope), trial

    def _integrate(self, parameters, start, B) -> tuple:
        """(H, M, Mirr, direction (n, c), path length (n,), dM / dB of the last sub-increment (n, c, c)) of the
        straight path from the start state to B."""
        arguments, passes = self._path_arguments(parameters, start, B)
        self._integrator(passes)(*arguments)
        distance, direction, H, M, Mirr, last_slope = arguments[-6:]
        return H, M, Mirr, direction, distance, last_slope

    def _path_arguments(self, parameters, start, B) -> tuple:
        """(contiguous _integrate_host arguments of the straight path from the start state to B, its numpy passes);
        RuntimeError for a non-finite B or more than MAX_SUBSTEPS passes."""
        change = B - start.B
        distance = np.sqrt(np.einsum('nc,nc->n', change, change))
        moved = distance > 0.0
        direction = np.where(moved[:, None], change / np.where(moved, distance, 1.0)[:, None], start.direction)
        largest_increment = MAX_SUBSTEP_FRACTION * MU0 * parameters[0]
        needed = np.max(distance / largest_increment[:, 0], initial=0.0)
        if not np.isfinite(needed):
            raise RuntimeError(f'{self.label}: non-finite flux density in a hysteretic element')
        if needed > MAX_SUBSTEPS:
            raise RuntimeError(
                f'{self.label}: one evaluation moves B by up to {float(distance.max()):.4g} T, which needs '
                f'{int(np.ceil(needed))} sub-increments of {MAX_SUBSTEP_FRACTION:g} mu0 Ms (cap {MAX_SUBSTEPS}); '
                'use a smaller time_step (or check that the Newton iteration is not diverging)')
        inputs = (*parameters, largest_increment, start.B, distance, direction)
        outputs = (start.H.copy(), start.M.copy(), start.Mirr.copy(), np.empty(change.shape + change.shape[1:]))
        return (*(np.ascontiguousarray(values) for values in inputs), *outputs), max(int(np.ceil(needed)), 1)

    def _integrator(self, passes):
        """The host twin for a path of `passes` numpy passes (hysteresis.JilesAtherton._integrate: numba once it is
        loaded or this model's numpy passes have cost about its import and compile), else the numpy form."""
        integrate = host_twin('magnetic.vector_jiles_atherton', _integrate_host, _integrate_numba)
        if 'numba' in sys.modules or self._numpy_values >= _COLD_VALUES:
            return integrate
        self._numpy_values += _PASS_COST * passes * (self.size * self.components + _PASS_OVERHEAD_VALUES)
        return integrate.cpu

    def _turned_tangent(self, parameters, start, B, H, direction, distance, moved, last_slope) -> np.ndarray:
        """The symmetrised Jacobian of the integrated H(B): its column along the path direction d is (I / mu0 - dM /
        dB) d of the last sub-increment (exact), its columns across d central differences of H(B) over c - 1 unit
        directions across it; rows that did not move: the symmetrised last-sub-increment slope."""
        step = TURN_STEP * np.maximum(distance, MAX_SUBSTEP_FRACTION * MU0 * parameters[0][:, 0])
        column = np.einsum('nij,nj->ni', self._identity / MU0 - last_slope, direction)
        jacobian = column[:, :, None] * direction[:, None, :]
        for turn in _across_directions(direction):
            shift = step[:, None] * turn
            forward = self._integrate(parameters, start, B + shift)[0]
            backward = self._integrate(parameters, start, B - shift)[0]
            jacobian += ((forward - backward) / (2.0 * step[:, None]))[:, :, None] * turn[:, None, :]
        slope = _symmetrised(self._identity / MU0 - last_slope)
        return np.where(moved[:, None, None], _symmetrised(jacobian), slope)

    def reversible_slope(self, rows=None) -> np.ndarray:
        """dH / dB (n, c, c) at the accepted state without the irreversible part (stiffer than any irreversible slope:
        the first Newton pass of a step, where the direction of B is not known yet)."""
        ms, a, _k, c, alpha = self._parameters(rows)
        start = self._start(rows)
        _, jacobian, _ = _anhysteretic(ms, a, alpha, start.H, start.M)
        mixed = (c / MU0)[:, :, None] * jacobian
        feedback = (MU0 * (1.0 - alpha))[:, :, None]
        slope = np.linalg.solve(self._identity + feedback * mixed, mixed)
        return _symmetrised(self._identity / MU0 - slope)

    def accept(self, trial: JAState) -> None:
        self.state = trial

    def accept_rows(self, pieces) -> None:
        """Commit trials of disjoint row subsets [(rows, JAState), ...] as one new state (never in place)."""
        arrays = [value.copy() for value in (self.state.B, self.state.H, self.state.M, self.state.Mirr,
                                             self.state.direction)]
        for rows, trial in pieces:
            for array, value in zip(arrays, (trial.B, trial.H, trial.M, trial.Mirr, trial.direction)):
                array[rows] = value
        self.state = JAState(*arrays)
