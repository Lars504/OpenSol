"""Jiles-Atherton hysteresis of both H formulations (h_formulation.py, h_formulation3d.py): the law driven by H (B(H),
no inversion) and its magnetic term at the points of the Whitney mass. Host numpy, vectorised over rows.

The law is the one of hysteresis.py / vector_hysteresis.py (Jiles-Atherton, vector form of Bergqvist: the same Ms, a, k,
c, alpha), written in the effective field He = H + alpha M:
    Man = Ms L(|He| / a) He / |He|,  M = (1 - c) Mirr + c Man(He),  B = mu0 (H + M),
    dMirr = chi (chi . dHe)+ / (k |chi|),  chi = Man - Mirr  ((.)+: 0 where negative, so Mirr is frozen after a reversal
    until Man passes it: no negative irreversible susceptibility),
    dM / dH = (I - alpha X)^-1 X,  X = (1 - c) dMirr / dHe + c dMan / dHe  (>= 0).
One component: |chi| <= k max dMan / dHe holds along every path from rest, so alpha X <= alpha Ms / (3 a) < 1 (the
parameter rule of hysteresis.py, final here: beyond it B(H) is multivalued). The vector law has no such bound in
strongly rotating fields: a path that reaches alpha X = 1 raises. hysteresis_model 'component': one row per point and
axis (a diagonal tangent); 'vector': one row of two (triangles) or three (tetrahedra) components per point.

Integration (DirectJilesAtherton): the straight path from the accepted H to the new one, in increments of INCREMENT
max(a, |He| / 2) (1 - alpha X) and one remainder (their lengths depend on the states passed, not on the end: B(H) is
continuous). Per increment, with Man taken linear over it, dMirr / ds = Man - Mirr in s = int (n . dHe)+ / k (n = chi /
|chi| at the middle of the active part) has the closed form
    Mirr1 - Mirr0 = (1 - e^-s) chi* + (1 - phi) R,  phi = (1 - e^-s) / s,
chi* the gap where the motion opens it (after a reversal inside the increment, else at its start), R the rest of the
rise of Man: second order in the increment, no limit from k (Mirr -> Man in saturation). He at the end of each increment
solves He - alpha M(He) = H by Newton with the exact derivative. evaluate returns a trial, accept commits it.

Energy per volume, exact for the law (dW + dQ = H . dB):
    W = mu0 [H^2 / 2 + (1 - c) U(Mirr) + c U(Man) - alpha M^2 / 2],  U(m) = int_0^m a L^-1(m' / Ms) dm',
    dQ = mu0 (1 - c) (He - Han(Mirr)) . dMirr >= 0  (Man(Han(m)) = m, Man monotone),
W the stored energy (a function of the state, so it returns after a closed loop), Q the hysteresis loss: over a closed
loop exactly its area. Q is int He . dMirr (trapezoids of the increments) less the change of U(Mirr): 0 while Mirr is
frozen, elsewhere >= 0 up to the trapezoid error.

Newton step of the solver (what replaces the co-energy of h_saturation): from the accepted state the trial B(H) of one
component is a monotone function of H (up one branch, down another), so its step still has a convex potential int_Hn^H B
dH and the solver's line search, the root of dPhi / dalpha = update . residual, is its exact minimum. The vector law has
no potential (its Jacobian is not symmetric): the same line search then only finds where the residual along the update
vanishes (a root exists, since B grows at least like mu0 H); the tangent is symmetrised and its dM / dH floored at 0, so
the operator stays SPD and an update always starts downhill. The end of the loop is judged on the full Newton step
(h_common.NewtonExits), never on a potential. A law that needs more than MAX_INCREMENTS, meets alpha X >= 1 or gets a
non-finite H raises FieldNotConverged: the step is retaken shorter, or the run stops."""
from collections import namedtuple

import numpy as np

from ...core.constants import MU0
from ...core.sub_steps import FieldNotConverged
from .h_saturation import PointMass
from .hysteresis import JilesAtherton, langevin
from .vector_hysteresis import TURN_STEP, _across_directions, _anhysteretic

HYSTERESIS_MODELS = ('component', 'vector')   # = definition_h (its choices)
INCREMENT = 0.05          # largest |dHe| per increment / max(a, |He| / 2): Man linear over it, ~1e-4 Ms
MAX_INCREMENTS = 5000     # increments of one evaluation past which it raises
SOLVE_TOLERANCE = 1e-10   # defect of He - alpha M = H / (a + |He|) that ends an increment's Newton (Langevin round-off
#                           is ~1e-12 of it; the last correction is quadratic: far below)
SOLVE_ITERATIONS = 40
MIN_STIFFNESS = 1e-6      # smallest det(I - alpha X) taken as single valued
_SERIES = 1e-3            # s below which the exponential weights use their series
_INVERSE_ITERATIONS = 6   # Newton passes of the inverse Langevin function from a start within 5 %

# accepted or trial state per row (n, d): H, He = H + alpha M, Mirr [A/m]
JAFieldState = namedtuple('JAFieldState', 'field effective irreversible')
# one evaluation: its end state, M (n, d), dM / dH of the last increment (n, d, d), int He . dMirr of the path (n,)
JAFieldTrial = namedtuple('JAFieldTrial', 'state magnetisation slope work')
# the magnetic term of HystereticMass / JoinedMass at the points
HystereticPoints = namedtuple('HystereticPoints', 'flux trial')
JoinedPoints = namedtuple('JoinedPoints', 'flux parts')


def _norm(vectors) -> np.ndarray:
    return np.sqrt(np.einsum('nc,nc->n', vectors, vectors))


def _dot(first, second) -> np.ndarray:
    return np.einsum('nc,nc->n', first, second)


def _log_sinhc(x):
    """ln(sinh(x) / x) = int_0^x L of x >= 0."""
    small = x < 1e-2
    safe = np.where(small, 1.0, x)
    square = x * x
    series = square / 6.0 - square ** 2 / 180.0 + square ** 3 / 2835.0
    return np.where(small, series, safe + np.log1p(-np.exp(-2.0 * safe)) - np.log(2.0 * safe))


def _inverse_langevin(ratio):
    """x >= 0 with L(x) = ratio in [0, 1)."""
    ratio = np.clip(ratio, 0.0, 1.0 - 1e-12)
    x = ratio * (3.0 - ratio ** 2) / (1.0 - ratio ** 2)
    for _ in range(_INVERSE_ITERATIONS):
        value, slope = langevin(x)
        x = np.maximum(x - (value - ratio) / slope, 0.0)
    return x


def _solved(stiffness, label) -> np.ndarray:
    """Inverse (n, d, d) of I - alpha X (d 1, 2 or 3); FieldNotConverged where an eigenvalue has no positive real part
    (d 2: determinant and trace; d 3: also trace x sum of the principal minors - determinant, Routh-Hurwitz)."""
    if stiffness.shape[1] == 1:
        determinant = smallest = stiffness[:, 0, 0]
        adjugate = np.ones_like(stiffness)
    elif stiffness.shape[1] == 3:
        first, second, third = stiffness[:, 0], stiffness[:, 1], stiffness[:, 2]
        adjugate = np.stack((np.cross(second, third), np.cross(third, first), np.cross(first, second)), axis=2)
        determinant = _dot(first, adjugate[:, :, 0])
        trace, minors = np.einsum('nii->n', stiffness), np.einsum('nii->n', adjugate)
        smallest = np.minimum(np.minimum(determinant, trace), trace * minors - determinant)
    else:
        determinant = stiffness[:, 0, 0] * stiffness[:, 1, 1] - stiffness[:, 0, 1] * stiffness[:, 1, 0]
        smallest = np.minimum(determinant, stiffness[:, 0, 0] + stiffness[:, 1, 1])
        adjugate = np.empty_like(stiffness)
        adjugate[:, 0, 0], adjugate[:, 1, 1] = stiffness[:, 1, 1], stiffness[:, 0, 0]
        adjugate[:, 0, 1], adjugate[:, 1, 0] = -stiffness[:, 0, 1], -stiffness[:, 1, 0]
    if not (smallest > MIN_STIFFNESS).all():
        raise FieldNotConverged(f'{label}: dB / dH of the hysteresis loop has no finite positive value (ja_alpha x the '
                                'susceptibility reaches 1: a jump of the magnetisation at fixed H); ja_alpha ja_ms / 3 '
                                'is too close to ja_a, or a rotating field drives the vector model there')
    return adjugate / determinant[:, None, None]


def _relaxation(k, gap, rise, move, jacobian) -> tuple:
    """(dMirr (n, d), d dMirr / d move (n, d, d)) of one increment (module header): gap = Man - Mirr at its start,
    rise the change of Man over it, move that of He, jacobian dMan / dHe at its end (symmetric), k (n,)."""
    start, grow = _dot(gap, move), _dot(rise, move)
    crossing = (start < 0.0) & (start + grow > 0.0)   # the reversed gap opens inside the increment
    safe = np.where(crossing, grow, 1.0)
    share = np.where(start >= 0.0, 0.0, np.where(crossing, -start / safe, 1.0))   # frozen share of the increment
    left = 1.0 - share
    opened, rest = gap + share[:, None] * rise, left[:, None] * rise
    middle = opened + 0.5 * rest
    size = _norm(middle)
    inverse = np.where(size > 0.0, 1.0 / np.where(size > 0.0, size, 1.0), 0.0)
    normal = middle * inverse[:, None]
    along = np.maximum(_dot(normal, move), 0.0)
    s = left * along / k
    small = s < _SERIES
    safe = np.where(small, 1.0, s)
    decay = np.exp(-s)
    phi = np.where(small, 1.0 - s / 2.0 + s ** 2 / 6.0 - s ** 3 / 24.0, -np.expm1(-safe) / safe)
    bend = np.where(small, -0.5 + s / 3.0 - s ** 2 / 8.0 + s ** 3 / 30.0, (np.exp(-safe) - phi) / safe)   # dphi / ds
    closed = -np.expm1(-s)
    shift = closed[:, None] * opened + (1.0 - phi)[:, None] * rest
    # derivatives by the end point: share -> turn, s -> pace (row vectors), the rest by the product rule
    turn = np.where(crossing[:, None], -(gap + share[:, None] * (rise + np.einsum('nij,nj->ni', jacobian, move)))
                    / np.where(crossing, grow, 1.0)[:, None], 0.0)
    rising = rise[:, :, None] * turn[:, None, :]
    middle_slope = 0.5 * ((1.0 + share)[:, None, None] * jacobian + rising)
    projected = (move - _dot(normal, move)[:, None] * normal) * inverse[:, None]   # (I - n n^T) move / |middle|
    pace = left[:, None] * (normal + np.einsum('ni,nij->nj', projected, middle_slope)) - along[:, None] * turn
    pace /= k[:, None]
    slope = (closed[:, None, None] * (rising + share[:, None, None] * jacobian)
             + (1.0 - phi)[:, None, None] * (left[:, None, None] * jacobian - rising)
             + (decay[:, None] * opened - bend[:, None] * rest)[:, :, None] * pace[:, None, :])
    return shift, slope


class DirectJilesAtherton:
    """H-driven Jiles-Atherton law of n rows of `components` (1, 2 or 3) field components, parameters (n,) each, from
    the demagnetised state; holds the accepted JAFieldState (never written in place: solution states keep
    references)."""

    def __init__(self, ms, a, k, c, alpha, components, label):
        ms, a, k, c, alpha = (np.asarray(value, dtype=np.float64).reshape(-1) for value in (ms, a, k, c, alpha))
        if np.any((a > 0.0) & (alpha * ms / 3.0 >= a)):   # (a <= 0: named below)
            raise ValueError(f'{label}: needs ja_alpha ja_ms / 3 < ja_a: beyond it the anhysteretic curve folds back, '
                             'B is no function of H and the H formulation cannot run it')
        checked = JilesAtherton(ms, a, k, c, alpha, label=label)   # the parameter rules
        self.label = label
        self.components = int(components)
        self.parameters = (checked.ms, checked.a, checked.k, checked.c, checked.alpha)   # (n, 1) columns
        self._identity = np.eye(self.components)
        self.reset()

    def reset(self) -> None:
        shape = (self.parameters[0].shape[0], self.components)
        self.state = JAFieldState(np.zeros(shape), np.zeros(shape), np.zeros(shape))

    def accept(self, state) -> None:
        self.state = state

    def evaluate(self, field, rows=None) -> JAFieldTrial:
        """The law at H = field (n, d) after the straight path from the accepted state (rows: of these rows only); the
        accepted state stays. FieldNotConverged: module header."""
        state = self.state if rows is None else JAFieldState(*(value[rows] for value in self.state))
        parameters = self.parameters if rows is None else tuple(column[rows] for column in self.parameters)
        ms, a, _, c, _ = parameters
        change = field - state.field
        distance = _norm(change)
        if not np.isfinite(distance).all():
            raise FieldNotConverged(f'{self.label}: non-finite field in a hysteretic element')
        direction = change / np.where(distance > 0.0, distance, 1.0)[:, None]
        effective, irreversible = state.effective.copy(), state.irreversible.copy()
        anhysteretic, jacobian, transverse = _anhysteretic(ms, a, 0.0, effective, 0.0)
        slope = np.empty((distance.size, self.components, self.components))
        still = np.flatnonzero(distance == 0.0)
        if still.size:
            slope[still] = self._slope_at_rest(tuple(column[still] for column in parameters),
                                               (anhysteretic - irreversible)[still], jacobian[still])
        travelled, work = np.zeros(distance.size), np.zeros(distance.size)
        moving = np.flatnonzero(distance > 0.0)
        count = 0
        while moving.size:
            count += 1
            if count > MAX_INCREMENTS:
                raise FieldNotConverged(f'{self.label}: one evaluation moves H by up to {float(distance.max()):.4g} '
                                        f'A/m, more than {MAX_INCREMENTS} increments (is the Newton iteration '
                                        'diverging?)')
            local = tuple(column[moving] for column in parameters)
            here = effective[moving]
            gap = anhysteretic[moving] - irreversible[moving]
            feedback = local[4][:, 0] * np.maximum(_norm(gap) / local[2][:, 0], transverse[moving])
            step = INCREMENT * np.maximum(local[1][:, 0], 0.5 * _norm(here)) * np.maximum(1.0 - feedback, 1e-3)
            last = step >= distance[moving] - travelled[moving]
            reached = np.where(last, distance[moving], travelled[moving] + step)
            travelled[moving] = reached
            target = np.where(last[:, None], field[moving],
                              state.field[moving] + direction[moving] * reached[:, None])
            end, end_anhysteretic, end_transverse, shift, end_slope = self._increment(
                local, here, anhysteretic[moving], irreversible[moving], target)
            work[moving] += 0.5 * _dot(here + end, shift)
            effective[moving], anhysteretic[moving], transverse[moving] = end, end_anhysteretic, end_transverse
            irreversible[moving] += shift
            slope[moving] = end_slope
            moving = moving[~last]
        magnetisation = (1.0 - c) * irreversible + c * anhysteretic
        return JAFieldTrial(JAFieldState(field.copy(), effective, irreversible), magnetisation, slope, work)

    def _increment(self, parameters, start, anhysteretic, irreversible, target) -> tuple:
        """(He, Man, transverse dMan / dHe, dMirr, dM / dH) at the end of one increment to H = target from (He, Man,
        Mirr) = (start, anhysteretic, irreversible): Newton on He - alpha M(He) = target."""
        ms, a, k, c, alpha = parameters
        gap = anhysteretic - irreversible
        effective = target + alpha * ((1.0 - c) * irreversible + c * anhysteretic)   # M of the start: from below
        for _ in range(SOLVE_ITERATIONS):
            value, jacobian, transverse = _anhysteretic(ms, a, 0.0, effective, 0.0)
            shift, shift_slope = _relaxation(k[:, 0], gap, value - anhysteretic, effective - start, jacobian)
            defect = effective - alpha * ((1.0 - c) * (irreversible + shift) + c * value) - target
            susceptibility = (1.0 - c)[:, :, None] * shift_slope + c[:, :, None] * jacobian
            inverse = _solved(self._identity - alpha[:, :, None] * susceptibility, self.label)
            if (_norm(defect) <= SOLVE_TOLERANCE * (a[:, 0] + _norm(effective))).all():
                return effective, value, transverse, shift, susceptibility @ inverse
            effective = effective - np.einsum('nij,nj->ni', inverse, defect)
        raise FieldNotConverged(f'{self.label}: the effective field H + alpha M of an increment did not converge')

    def _slope_at_rest(self, parameters, gap, jacobian) -> np.ndarray:
        """dM / dH where H did not move: as if it went on along the open gap (the stiffer choice: an update that is too
        short, which the line search lengthens), the reversible part alone where that has no finite value."""
        _, _, k, c, alpha = parameters
        size = _norm(gap)
        scale = (1.0 - c[:, 0]) / (k[:, 0] * np.where(size > 0.0, size, 1.0))
        reversible = c[:, :, None] * jacobian
        full = reversible + scale[:, None, None] * gap[:, :, None] * gap[:, None, :]
        determinant = np.linalg.det(self._identity - alpha[:, :, None] * full)
        susceptibility = np.where((determinant > 1e-3)[:, None, None], full, reversible)
        return susceptibility @ _solved(self._identity - alpha[:, :, None] * susceptibility, self.label)

    def tangent(self, trial) -> np.ndarray:
        """Symmetric dM / dH (n, d, d) >= 0 of a trial: one component the exact derivative; more: along the path the
        last increment's derivative (exact), along the d - 1 directions across it central differences of the integrated
        law (turning H turns the whole path: vector_hysteresis), symmetrised, negative eigenvalues 0."""
        if self.components == 1:
            return np.maximum(trial.slope, 0.0)
        matrices = trial.slope.copy()
        change = trial.state.field - self.state.field
        distance = _norm(change)
        moved = np.flatnonzero(distance > 0.0)
        if moved.size:
            along = change[moved] / distance[moved][:, None]
            shift = TURN_STEP * np.maximum(distance[moved], INCREMENT * self.parameters[1][moved, 0])[:, None]
            field = trial.state.field[moved]
            slopes = np.einsum('nij,nj->ni', matrices[moved], along)[:, :, None] * along[:, None, :]
            for across in _across_directions(along):
                forward = self.evaluate(field + shift * across, moved).magnetisation
                backward = self.evaluate(field - shift * across, moved).magnetisation
                turned = (forward - backward) / (2.0 * shift)
                slopes += turned[:, :, None] * across[:, None, :]
            matrices[moved] = slopes
        values, vectors = np.linalg.eigh(0.5 * (matrices + np.swapaxes(matrices, 1, 2)))
        return np.einsum('nik,nk,njk->nij', vectors, np.maximum(values, 0.0), vectors)

    def _pinning_energy(self, irreversible) -> np.ndarray:
        """U(Mirr) = Ms a (m x - ln(sinh(x) / x)), m = |Mirr| / Ms = L(x) [A^2/m^2] per row (x error: second order)."""
        ms, a = self.parameters[0][:, 0], self.parameters[1][:, 0]
        ratio = _norm(irreversible) / ms
        x = _inverse_langevin(ratio)
        return ms * a * (ratio * x - _log_sinhc(x))

    def stored(self, trial) -> np.ndarray:
        """Stored energy density W [J/m^3] per row (module header)."""
        ms, a, _, c, alpha = (column[:, 0] for column in self.parameters)
        state = trial.state
        x = _norm(state.effective) / a
        anhysteretic = ms * a * (langevin(x)[0] * x - _log_sinhc(x))   # U(Man) = He . Man - int Man dHe
        return MU0 * (0.5 * _dot(state.field, state.field) + (1.0 - c) * self._pinning_energy(state.irreversible)
                      + c * anhysteretic - 0.5 * alpha * _dot(trial.magnetisation, trial.magnetisation))

    def dissipated(self, trial) -> np.ndarray:
        """Hysteresis loss Q [J/m^3] per row of the path from the accepted state to the trial."""
        change = self._pinning_energy(trial.state.irreversible) - self._pinning_energy(self.state.irreversible)
        return MU0 * (1.0 - self.parameters[3][:, 0]) * (trial.work - change)


class HystereticMass(PointMass):
    """The magnetic term of p hysteretic window elements (h_saturation.PointMass geometry; ja_* (p,) per element):
    the interface of h_saturation.SaturableMass, every evaluation a trial from the accepted state; pending / accept
    commit one."""

    def __init__(self, positions, dofs, basis, weights, parameters, model, label):
        if model not in HYSTERESIS_MODELS:
            raise ValueError(f'{label}: hysteresis_model must be one of {HYSTERESIS_MODELS}, got {model!r}')
        super().__init__(positions, dofs, basis, weights)
        axes = basis.shape[-1]
        self.components = 1 if model == 'component' else axes
        self._identity = np.eye(axes)
        rows = weights.shape[1] * (axes // self.components)   # per element
        self.law = DirectJilesAtherton(*(np.repeat(np.asarray(values, dtype=np.float64), rows)
                                         for values in parameters), self.components, label)

    def terms(self, field) -> HystereticPoints:
        trial = self.law.evaluate(field.reshape(-1, self.components))
        return HystereticPoints(MU0 * (field + trial.magnetisation.reshape(field.shape)), trial)

    def _slopes(self, slope, field_shape) -> np.ndarray:
        """dB / dH from dM / dH rows: (p, q, axes) diagonal (component) or (p, q, axes, axes)."""
        if self.components == 1:
            return MU0 * (1.0 + slope.reshape(field_shape))
        return MU0 * (self._identity + slope.reshape(*field_shape, field_shape[-1]))

    def tangent(self, terms) -> np.ndarray:
        """sum_q w_q W_i . dB/dH W_j (p, k, k), symmetric positive (unscaled: x c0 / dt by the caller)."""
        slopes = self._slopes(self.law.tangent(terms.trial), terms.flux.shape)
        weighted = self.basis * self.weights[..., None, None]
        weighted = (weighted * slopes[:, :, None, :] if self.components == 1
                    else np.einsum('pqid,pqde->pqie', weighted, slopes))
        return np.einsum('pqid,pqjd->pij', weighted, self.basis)

    def _summed(self, density) -> np.ndarray:
        """Per element sum_q w_q x the density of its rows [J per depth unit / J]."""
        return np.einsum('pq,pq->p', self.weights, density.reshape(*self.weights.shape, -1).sum(axis=2))

    def stored_energy(self, field, terms) -> float:
        return float(self._summed(self.law.stored(terms.trial)).sum())

    def line_terms(self, field, change, flux, alpha) -> tuple:
        """As h_saturation.SaturableMass.line_terms (the second one, of the vector law, with the last increment's slope:
        it only steers the search)."""
        terms = self.terms(field + alpha * change)
        first = float(np.einsum('pq,pqd,pqd->', self.weights, change, terms.flux - flux))
        slopes = self._slopes(terms.trial.slope, terms.flux.shape)
        moved = change * slopes if self.components == 1 else np.einsum('pqde,pqe->pqd', slopes, change)
        return first, float(np.einsum('pq,pqd,pqd->', self.weights, change, moved))

    def pending(self, terms) -> tuple:
        """(end state, hysteresis loss per element [J per depth unit / J]) of a solved step, for accept."""
        return terms.trial.state, self._summed(self.law.dissipated(terms.trial))


class JoinedMass:
    """Several magnetic terms over disjoint elements as one (the interface of h_saturation.SaturableMass; point fields
    are tuples, one entry per part)."""

    def __init__(self, parts):
        self.parts = tuple(parts)
        self.positions = np.concatenate([part.positions for part in self.parts])
        self.dofs = np.concatenate([part.dofs for part in self.parts])

    def field(self, values) -> tuple:
        return tuple(part.field(values) for part in self.parts)

    def terms(self, field) -> JoinedPoints:
        terms = tuple(part.terms(values) for part, values in zip(self.parts, field))
        return JoinedPoints(tuple(part.flux for part in terms), terms)

    def forces(self, point_values) -> np.ndarray:
        return np.concatenate([part.forces(values) for part, values in zip(self.parts, point_values)])

    def tangent(self, terms) -> np.ndarray:
        return np.concatenate([part.tangent(values) for part, values in zip(self.parts, terms.parts)])

    def stored_energy(self, field, terms) -> float:
        return sum(part.stored_energy(*values) for part, *values in zip(self.parts, field, terms.parts))

    def mean_flux(self, terms) -> np.ndarray:
        return np.concatenate([part.mean_flux(values) for part, values in zip(self.parts, terms.parts)])

    def line_terms(self, field, change, flux, alpha) -> tuple:
        pairs = [part.line_terms(*values, alpha) for part, *values in zip(self.parts, field, change, flux)]
        return sum(first for first, _ in pairs), sum(second for _, second in pairs)
