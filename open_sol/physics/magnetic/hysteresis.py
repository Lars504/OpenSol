"""Jiles-Atherton hysteresis with B as the input (the inverse model of Lederer et al., IEEE Trans. Magn. 35 (1999)
1211), vectorised over elements (2D: elements; 3D: elements or rule points) and applied per component (x, y [, z]
independently: a component-wise model, exact for fields along one axis, an approximation for rotating fields).
Per component:
    He = H + alpha M,  Man = Ms L(He / a),  L(x) = coth x - 1 / x,
    dMirr / dBe = (Man - Mirr) / (mu0 k delta)   (0 when (Man - Mirr) delta < 0),  delta = sign(dB),
    dM / dB = X / (1 + mu0 (1 - alpha) X),  X = (1 - c) dMirr / dBe + c dMan / dHe / mu0,
    dBe = dB - mu0 (1 - alpha) dM,  H = B / mu0 - M,
integrated by explicit Euler in sub-increments of MAX_SUBSTEP_FRACTION mu0 Ms per component plus the remainder: an
evaluation that would need more than MAX_SUBSTEPS raises (a smaller time step) instead of coarsening. JilesAtherton
holds the accepted state (B, H, M, Mirr, last direction); evaluate(B) returns the trial (H, dH/dB, state) from the
accepted state without changing it, accept(trial) commits it. Pure numpy (host)."""
from dataclasses import dataclass

import numpy as np

from ...core.constants import MU0

JA_PARAMETERS = ('ja_ms', 'ja_a', 'ja_k', 'ja_c', 'ja_alpha')   # material arrays: Ms [A/m], a [A/m], k [A/m], c, alpha
MAX_SUBSTEP_FRACTION = 2e-3     # largest |dB| per Euler sub-increment / (mu0 Ms)
MAX_SUBSTEPS = 20000            # sub-increments of one evaluation past which evaluate raises (|dB| > 40 mu0 Ms)
_SMALL_ARGUMENT = 1e-4          # |x| below which L(x) and L'(x) use their series


def langevin(x):
    """(L(x), L'(x)) of an array, the series x / 3 - x^3 / 45, 1 / 3 - x^2 / 15 near 0."""
    x = np.asarray(x, dtype=np.float64)
    small = np.abs(x) < _SMALL_ARGUMENT
    safe = np.where(small, 1.0, x)
    value = np.where(small, x / 3.0 - x ** 3 / 45.0, 1.0 / np.tanh(safe) - 1.0 / safe)
    hyperbolic = np.sinh(np.clip(safe, -700.0, 700.0))
    slope = np.where(small, 1.0 / 3.0 - x ** 2 / 15.0, 1.0 / safe ** 2 - 1.0 / hyperbolic ** 2)
    return value, slope


@dataclass(frozen=True)
class JAState:
    """Per element and component (n, components): flux density B [T], field H [A/m], magnetisation M and its
    irreversible part Mirr [A/m], the sign of the last increment (+1 / -1)."""
    B: np.ndarray
    H: np.ndarray
    M: np.ndarray
    Mirr: np.ndarray
    direction: np.ndarray


class JilesAtherton:
    """Component-wise inverse Jiles-Atherton model of n elements (parameters (n,) arrays, checked) from the
    demagnetised state (B = H = M = 0); components: field components per element (2: the 2D in-plane field, 3: the 3D
    field)."""

    def __init__(self, ms, a, k, c, alpha, label='Jiles-Atherton', components=2):
        ms, a, k, c, alpha = (np.asarray(value, dtype=np.float64).reshape(-1) for value in (ms, a, k, c, alpha))
        if not (ms.shape == a.shape == k.shape == c.shape == alpha.shape):
            raise ValueError(f'{label}: the parameter arrays differ in length')
        checks = ((ms > 0.0, 'ja_ms > 0'), (a > 0.0, 'ja_a > 0'), (k > 0.0, 'ja_k > 0'),
                  ((c >= 0.0) & (c < 1.0), '0 <= ja_c < 1'), ((alpha >= 0.0) & (alpha < 1.0), '0 <= ja_alpha < 1'))
        for valid, rule in checks:
            if not (np.all(np.isfinite(ms + a + k + c + alpha)) and valid.all()):
                raise ValueError(f'{label}: needs finite {rule} in every hysteretic element')
        # stability of the explicit model: the initial differential susceptibility Ms / (3 a) must exceed alpha's
        # feedback (a - alpha Ms / 3 > 0), else dM / dHe diverges at the origin
        if np.any(alpha * ms / 3.0 >= a):
            raise ValueError(f'{label}: needs ja_alpha ja_ms / 3 < ja_a (else the anhysteretic curve folds back)')
        if components not in (2, 3):
            raise ValueError(f'{label}: components must be 2 or 3, got {components!r}')
        self.label = label
        self.components = int(components)
        self.ms, self.a, self.k, self.c, self.alpha = (value[:, None] for value in (ms, a, k, c, alpha))
        self.reset()

    def reset(self) -> None:
        """Back to the demagnetised state (B = H = M = Mirr = 0, last direction +1)."""
        size = self.ms.shape[0]
        zeros = np.zeros((size, self.components))
        self.state = JAState(zeros, zeros.copy(), zeros.copy(), zeros.copy(), np.ones((size, self.components)))

    @property
    def size(self) -> int:
        return self.ms.shape[0]

    def _parameters(self, rows) -> tuple:
        """(ms, a, k, c, alpha) as (n, 1) columns of all elements (rows None) or of the given rows."""
        columns = (self.ms, self.a, self.k, self.c, self.alpha)
        return columns if rows is None else tuple(column[rows] for column in columns)

    @staticmethod
    def _slopes(parameters, H, M, Mirr, direction):
        """(dM / dB, dMirr / dBe) at a state for increments of sign `direction` (parameters: _parameters)."""
        ms, a, k, c, alpha = parameters
        effective = H + alpha * M
        value, slope = langevin(effective / a)
        anhysteretic = ms * value
        anhysteretic_slope = ms / a * slope
        gap = anhysteretic - Mirr
        irreversible = np.where(gap * direction > 0.0, gap / (MU0 * k * direction), 0.0)
        mixed = (1.0 - c) * irreversible + c * anhysteretic_slope / MU0
        return mixed / (1.0 + MU0 * (1.0 - alpha) * mixed), irreversible

    def evaluate(self, B, rows=None) -> tuple:
        """(H, dH / dB, trial JAState) at flux density B (n, components), all (n, components), from the accepted
        state; the slope is that of each row's last sub-increment (the exact derivative of the integrated H(B)),
        direction kept where B did not move. Every sub-increment stays <= MAX_SUBSTEP_FRACTION mu0 Ms; a change needing
        more than MAX_SUBSTEPS of them, or a non-finite B, raises RuntimeError (the accuracy is never traded for the
        cap). rows: (r,) element indices: B, the results and the trial state belong to those rows only (accept such a
        trial through accept_rows)."""
        B = np.asarray(B, dtype=np.float64)
        start = self.state if rows is None else JAState(*(value[rows] for value in (
            self.state.B, self.state.H, self.state.M, self.state.Mirr, self.state.direction)))
        parameters = self._parameters(rows)
        ms, alpha = parameters[0], parameters[4]
        if B.shape != start.B.shape:
            raise ValueError(f'{self.label}: evaluate needs B of shape {start.B.shape}, got {B.shape}')
        change = B - start.B
        direction = np.where(change > 0.0, 1.0, np.where(change < 0.0, -1.0, start.direction))
        needed = np.max(np.abs(change) / (MAX_SUBSTEP_FRACTION * MU0 * ms), initial=0.0)
        if not np.isfinite(needed):
            raise RuntimeError(f'{self.label}: non-finite flux density in a hysteretic element')
        if needed > MAX_SUBSTEPS:
            raise RuntimeError(
                f'{self.label}: one evaluation moves B by up to {float(np.max(np.abs(change))):.4g} T, which needs '
                f'{int(np.ceil(needed))} sub-increments of {MAX_SUBSTEP_FRACTION:g} mu0 Ms (cap {MAX_SUBSTEPS}); '
                'use a smaller time_step (or check that the Newton iteration is not diverging)')
        largest_increment = MAX_SUBSTEP_FRACTION * MU0 * ms
        distance = np.abs(change)
        travelled = np.zeros_like(distance)
        H, M, Mirr = start.H.copy(), start.M.copy(), start.Mirr.copy()
        last_slope = None
        for index in range(max(int(np.ceil(needed)), 1)):
            slope, irreversible = self._slopes(parameters, H, M, Mirr, direction)
            # full sub-increments, then the remainder: H(B) is continuous and piecewise linear, last_slope its exact
            # derivative (an even split over a count shared by the rows makes H(B) jump where the count changes)
            last_slope = slope if last_slope is None else np.where(travelled < distance, slope, last_slope)
            reached = np.minimum(distance, (index + 1) * largest_increment)
            increment = direction * (reached - travelled)
            travelled = reached
            dM = slope * increment
            Mirr = Mirr + irreversible * (increment - MU0 * (1.0 - alpha) * dM)
            M = M + dM
            H = (start.B + direction * travelled) / MU0 - M
        trial = JAState(B.copy(), H, M, Mirr, direction)
        return H, 1.0 / MU0 - last_slope, trial

    def reversible_slope(self, rows=None) -> np.ndarray:
        """dH / dB at the accepted state without the irreversible part: the larger (stiffer) of the slopes for rising
        and falling B, so a Newton step from it never overshoots a reversal."""
        parameters = self._parameters(rows)
        H, M = (value if rows is None else value[rows] for value in (self.state.H, self.state.M))
        ms, a, _k, c, alpha = parameters
        _, slope = langevin((H + alpha * M) / a)
        mixed = c * ms / a * slope / MU0
        return 1.0 / MU0 - mixed / (1.0 + MU0 * (1.0 - alpha) * mixed)

    def accept(self, trial: JAState) -> None:
        self.state = trial

    def accept_rows(self, pieces) -> None:
        """Commit trials of row subsets [(rows, JAState of evaluate(B, rows)), ...] (disjoint rows) as one new state;
        the other rows keep theirs. The accepted arrays are never written in place (solution_state keeps references)."""
        arrays = [value.copy() for value in (self.state.B, self.state.H, self.state.M, self.state.Mirr,
                                             self.state.direction)]
        for rows, trial in pieces:
            for array, value in zip(arrays, (trial.B, trial.H, trial.M, trial.Mirr, trial.direction)):
                array[rows] = value
        self.state = JAState(*arrays)
