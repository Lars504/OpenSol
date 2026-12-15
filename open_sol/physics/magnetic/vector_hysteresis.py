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
H(B) is continuous; more than MAX_SUBSTEPS raises. The tangent dH / dB = I / mu0 - dM / dB of the last sub-increment
(the exact derivative of that sub-increment's linear map with its start held; along a fixed direction the exact
derivative of H(B)), symmetrised. Pure numpy (host)."""
import numpy as np

from ...core.constants import MU0
from .hysteresis import _SMALL_ARGUMENT, MAX_SUBSTEP_FRACTION, MAX_SUBSTEPS, JAState, JilesAtherton, langevin


def _langevin_ratio(x):
    """L(x) / x of an array (x >= 0), the series 1 / 3 - x^2 / 45 near 0."""
    small = x < _SMALL_ARGUMENT
    safe = np.where(small, 1.0, x)
    return np.where(small, 1.0 / 3.0 - x * x / 45.0, (1.0 / np.tanh(safe) - 1.0 / safe) / safe)


def _symmetrised(matrices):
    return 0.5 * (matrices + np.swapaxes(matrices, -1, -2))


class VectorJilesAtherton:
    """Vector inverse Jiles-Atherton model of n rows (parameters (n,) arrays, checked by the rules of
    hysteresis.JilesAtherton) from the demagnetised state; the interface of hysteresis.JilesAtherton with matrix slopes:
    evaluate -> (H (n, c), dH / dB (n, c, c) symmetric, trial JAState), reversible_slope -> (n, c, c). JAState.direction
    holds the unit direction of the last B increment per row (0 before the first)."""

    def __init__(self, ms, a, k, c, alpha, label='Jiles-Atherton', components=2):
        checked = JilesAtherton(ms, a, k, c, alpha, label=label, components=components)   # the parameter rules
        self.label = label
        self.components = checked.components
        self.ms, self.a, self.k, self.c, self.alpha = checked.ms, checked.a, checked.k, checked.c, checked.alpha
        self._identity = np.eye(self.components)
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

    def _anhysteretic(self, parameters, H, M) -> tuple:
        """(Man (n, c), dMan / dHe (n, c, c), transverse susceptibility Ms L(x) / (x a) (n,)) at the state."""
        ms, a, _k, _c, alpha = parameters
        effective = H + alpha * M
        norm = np.sqrt(np.einsum('nc,nc->n', effective, effective))
        x = norm / a[:, 0]
        value, slope = langevin(x)
        ratio = _langevin_ratio(x)
        unit = effective / np.where(norm > 0.0, norm, 1.0)[:, None]   # 0 at He = 0 (the slope is isotropic there)
        outer = unit[:, :, None] * unit[:, None, :]
        jacobian = (ms / a)[:, :, None] * (slope[:, None, None] * outer
                                           + ratio[:, None, None] * (self._identity - outer))
        return ms * value[:, None] * unit, jacobian, (ms / a)[:, 0] * ratio

    def _slopes(self, parameters, H, M, Mirr, direction, increment) -> tuple:
        """(dM / dB (n, c, c), dMirr / dBe (n, c, c)) at a state for the sub-increment `increment` (n, c) of B along
        the unit `direction` (n, c). Explicit Euler closes s = chi . dBe / (mu0 k |chi|) of the gap chi per
        sub-increment. The part of chi across the direction (B fixed across) closes kappa s: moving Mirr across by d
        moves M, He and Man across, so that part changes by -kappa d, kappa = 1 + chi_t (1 - alpha) (1 - c) /
        (1 + c chi_t (1 - alpha)) (chi_t the transverse anhysteretic susceptibility); past kappa s = 1 it is limited to
        closing (else it flips sign, and grows past kappa s = 2: round-off turns into a transverse H in saturation).
        The part along the direction is the scalar model's (unchanged: along one axis chi has no part across)."""
        ms, a, k, c, alpha = parameters
        anhysteretic, jacobian, transverse = self._anhysteretic(parameters, H, M)
        gap = anhysteretic - Mirr
        size = np.sqrt(np.einsum('nc,nc->n', gap, gap))
        active = (np.einsum('nc,nc->n', gap, direction) > 0.0) & (size > 0.0)
        scale = np.where(active, 1.0 / (MU0 * k[:, 0] * np.where(size > 0.0, size, 1.0)), 0.0)
        feedback = MU0 * (1.0 - alpha)

        def solved(irreversible):
            mixed = (1.0 - c)[:, :, None] * irreversible + (c / MU0)[:, :, None] * jacobian
            return np.linalg.solve(self._identity + feedback[:, :, None] * mixed, mixed)

        irreversible = scale[:, None, None] * gap[:, :, None] * gap[:, None, :]
        slope = solved(irreversible)
        effective = increment - feedback * np.einsum('nij,nj->ni', slope, increment)
        coupled = transverse * (1.0 - alpha[:, 0])
        stiffness = 1.0 + coupled * (1.0 - c[:, 0]) / (1.0 + c[:, 0] * coupled)
        closed = stiffness * scale * np.einsum('nc,nc->n', gap, effective)   # kappa s of each row
        along = np.einsum('nc,nc->n', gap, direction)[:, None] * direction
        across = gap - along
        limited = closed > 1.0
        if not (limited & np.any(across != 0.0, axis=1)).any():
            return slope, irreversible
        weight = np.where(limited, 1.0 / np.where(limited, closed, 1.0), 1.0)
        irreversible = scale[:, None, None] * (along + weight[:, None] * across)[:, :, None] * gap[:, None, :]
        return solved(irreversible), irreversible

    def _start(self, rows) -> JAState:
        if rows is None:
            return self.state
        return JAState(*(value[rows] for value in (self.state.B, self.state.H, self.state.M, self.state.Mirr,
                                                   self.state.direction)))

    def evaluate(self, B, rows=None) -> tuple:
        """(H (n, c), dH / dB (n, c, c) symmetrised, trial JAState) at flux density B (n, c) from the accepted state
        (rows: as hysteresis.JilesAtherton.evaluate). Every sub-increment stays <= MAX_SUBSTEP_FRACTION mu0 Ms along the
        path; more than MAX_SUBSTEPS of them, or a non-finite B, raises RuntimeError."""
        B = np.asarray(B, dtype=np.float64)
        start = self._start(rows)
        parameters = self._parameters(rows)
        ms, alpha = parameters[0], parameters[4]
        if B.shape != start.B.shape:
            raise ValueError(f'{self.label}: evaluate needs B of shape {start.B.shape}, got {B.shape}')
        change = B - start.B
        distance = np.sqrt(np.einsum('nc,nc->n', change, change))
        moved = distance > 0.0
        direction = np.where(moved[:, None], change / np.where(moved, distance, 1.0)[:, None], start.direction)
        largest_increment = MAX_SUBSTEP_FRACTION * MU0 * ms[:, 0]
        needed = np.max(distance / largest_increment, initial=0.0)
        if not np.isfinite(needed):
            raise RuntimeError(f'{self.label}: non-finite flux density in a hysteretic element')
        if needed > MAX_SUBSTEPS:
            raise RuntimeError(
                f'{self.label}: one evaluation moves B by up to {float(distance.max()):.4g} T, which needs '
                f'{int(np.ceil(needed))} sub-increments of {MAX_SUBSTEP_FRACTION:g} mu0 Ms (cap {MAX_SUBSTEPS}); '
                'use a smaller time_step (or check that the Newton iteration is not diverging)')
        feedback = MU0 * (1.0 - alpha)
        travelled = np.zeros_like(distance)
        H, M, Mirr = start.H.copy(), start.M.copy(), start.Mirr.copy()
        last_slope = None
        for index in range(max(int(np.ceil(needed)), 1)):
            # full sub-increments, then the remainder (hysteresis.JilesAtherton.evaluate): H(B) continuous
            reached = np.minimum(distance, (index + 1) * largest_increment)
            increment = direction * (reached - travelled)[:, None]
            slope, irreversible = self._slopes(parameters, H, M, Mirr, direction, increment)
            last_slope = slope if last_slope is None else np.where((travelled < distance)[:, None, None], slope,
                                                                   last_slope)
            travelled = reached
            dM = np.einsum('nij,nj->ni', slope, increment)
            Mirr = Mirr + np.einsum('nij,nj->ni', irreversible, increment - feedback * dM)
            M = M + dM
            H = (start.B + direction * travelled[:, None]) / MU0 - M
        trial = JAState(B.copy(), H, M, Mirr, direction)
        return H, _symmetrised(self._identity / MU0 - last_slope), trial

    def reversible_slope(self, rows=None) -> np.ndarray:
        """dH / dB (n, c, c) at the accepted state without the irreversible part (stiffer than any irreversible slope:
        the first Newton pass of a step, where the direction of B is not known yet)."""
        parameters = self._parameters(rows)
        start = self._start(rows)
        _, jacobian, _ = self._anhysteretic(parameters, start.H, start.M)
        _ms, _a, _k, c, alpha = parameters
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
