"""Reduced Bloch mode expansion: the bands of a periodic structure at many Bloch vectors from full eigen solves at a few
of them, L(k) u = lambda M u with a diagonal M, every accepted band checked by its true residual (`solve_bands`). Host
numpy, complex128, no physics: the caller supplies the operator product, the full solver and the Bloch phase."""
# Basis. A Bloch mode is u = exp(-j k . r) x a periodic part, and the periodic parts change slowly with k, so the exact
# modes U_j of a few k_j, carried to k_i by their phase, span the modes at k_i well:
#     Phi_i = [P(i, j) U_j]_j,   P(i, j) = diag exp(-j (k_i - k_j) . r) = P(i, 0) P(0, j).
# The phases factor, so Phi_i = P(i, 0) Psi with ONE set Psi = [P(0, j) U_j] for all k, and since M is diagonal and |P|
# = 1 the Gram matrix Phi_i^H M Phi_i = Psi^H M Psi does not depend on k either. So Psi is orthonormalised once,
# Psi -> Q (Q^H M Q = 1), and V_i = P(i, 0) Q is orthonormal at every k. Later exact solves only append columns to Q.
# Projection. H_i = V_i^H L(k_i) V_i is dense and small; it is kept per k and grows by the new rows and columns.
#  - Hermitian: the new columns need L V_new only, the new rows are their conjugates. H_i y = theta y.
#  - general (loss, absorbing layers): the new rows V_new^H L V_old need L V_old, which is not stored (n x basis per k):
#    those products are repeated for every k after every exact solve. (Q^H M Q) is kept once, Q is orthonormal in the
#    Euclidean product (a complex M gives no norm) and the pencil (H_i, Q^H M Q) is reduced to a standard one.
# Orthonormalisation: two classical Gram-Schmidt passes against Q, then a QR of the sqrt(M)-scaled remainder and the
# singular values of its R: they are the square roots of the eigenvalues of the scaled Gram matrix, so they show the
# same dependent directions, but down to 1e-15 instead of 1e-8 of a mode. All exact modes stay in the basis, also those
# beyond n_bands.
#
# Errors, for a pair (theta, u) with the residual r = L u - theta M u:
#  - Hermitian: an exact eigenvalue lies within radius = ||M^-1/2 r|| / ||M^1/2 u|| of theta (Krylov-Weinstein), and k
#    M-orthogonal pairs belong to k different eigenvalues, within sqrt(k) x the largest radius (Kahan): no band is
#    invented. The error itself is of second order, radius^2 / distance to the bands outside the basis.
#  - general: the error is of FIRST order in the residual, and the condition number of the eigenvalue multiplies it
#    (large near an exceptional point): radius is then a scale, not a bound.
#
# Which Ritz pairs are bands. Wanted are the n_bands eigenvalues nearest the target. In the interior of a spectrum a
# Ritz value can lie near the target without any eigenvalue there: a 3D curl-curl operator has a huge space of static
# gradients (lambda = 0), a phase-shifted mode is not quite free of divergence, and a mixture of such a gradient with a
# high mode has its Rayleigh quotient anywhere between. Its residual is of the order of theta itself and need not go
# away with a better basis, so counting it as a band could demand an exact solve at every k. The pairs are walked in the
# order of their distance to the target until n_bands are chosen:
#  1. residual <= tolerance: a band.
#  2. residual > SPURIOUS_RESIDUAL and nearly no overlap with the modes of the neighbouring exact solves (squared
#     overlap with their span < PARTNER_WEIGHT, and < SKIPPED_WEIGHT over all skipped pairs of this k): skipped as
#     spurious.
#  3. anything else: a band that is not resolved yet; it is chosen, its residual demands another exact solve.
# The basis holds the neighbours' modes entirely, so (hermitian) the squared overlaps of one such mode with all Ritz
# vectors sum to 1: by SKIPPED_WEIGHT more than half of every known band stays in pairs that were not skipped. The
# overlap test counts ALL modes of the exact solves, not only the wanted ones: a band just outside the wanted set of a
# neighbour is a partner too.
#  4. Guard pairs: once the chosen bands meet the tolerance, the partnered pairs behind them (as many as the exact
#     solves return more modes than wanted) are checked too. One above the tolerance whose radius reaches nearer to the
#     target than the farthest chosen band may belong into the set, so it demands an exact solve as well.
# Every doubt about a band that the neighbouring exact solves know therefore costs an exact solve. What remains is a
# band that they do not know, which no residual can show: see `solve_bands`.
import math
from dataclasses import dataclass, field

import numpy as np

SPURIOUS_RESIDUAL = 0.1      # relative residual above which a pair says nothing about an eigenvalue near it
PARTNER_WEIGHT = 0.1         # squared overlap with the span of a neighbouring exact solve that makes a pair a band
SKIPPED_WEIGHT = 0.5         # the skipped pairs of one k hold less than this of the modes of a neighbour in total
RANK_TOLERANCE = 1e-10       # part of a unit mode that is new to the basis, below which it is dropped
STATIC_FRACTION = 1e-3       # |lambda| of a relative residual is at least this x the largest exact |lambda| (or target)
HERMITIAN_TOLERANCE = 1e-6   # largest |H - H^H| / |H| of a projected operator (single precision coefficients pass)
PHASE_TOLERANCE = 1e-6       # largest error of |phase| = 1 and of phase(i, 0) phase(0, j) = phase(i, j)
CHUNK_BYTES = 256 * 2 ** 20  # block of vectors handed to apply_operator at once (at least one column)


@dataclass(eq=False)
class BlochBands:
    """Bands of nk Bloch vectors: `eigenvalues` (nk, n_bands), those nearest the target, ascending by their real part
    (nan: not found); `residuals` ||L u - lambda M u|| / (|lambda| ||M u||) and `radii` ||M^-1/2 r|| / ||M^1/2 u|| (the
    unit of lambda; hermitian: an exact eigenvalue lies that near) of the same shape; `exact` (nk,) solved by the full
    solver; `converged` (nk,) every residual within the tolerance and no unresolved band that may belong into the set;
    `skipped` (nk,) Ritz pairs left out as spurious; `basis_size`; `warnings` (texts). `vectors(index)` builds the
    modes. The object keeps the basis alive."""
    eigenvalues: np.ndarray
    residuals: np.ndarray
    radii: np.ndarray
    exact: np.ndarray
    converged: np.ndarray
    skipped: np.ndarray
    basis_size: int
    warnings: list
    _reconstruct: object = field(repr=False)

    @property
    def n_exact(self) -> int:
        """Number of full eigen solves."""
        return int(np.count_nonzero(self.exact))

    def vectors(self, index) -> np.ndarray:
        """(n, n_bands) modes at k_values[index] in the order of `eigenvalues`, those whose residuals are reported; norm
        1 in the M product (hermitian) or the Euclidean one. ValueError where a band was not found."""
        return self._reconstruct(int(index))


def solve_bands(k_values, apply_operator, mass, exact_modes, phase, n_bands, target, *, tolerance, hermitian,
                max_exact=None, checkpoint=None) -> BlochBands:
    """The n_bands eigenvalues lambda of L(k) u = lambda M u nearest `target` (a lambda, not a frequency) at every Bloch
    vector of k_values (nk,) or (nk, d), best in the order of a path.

    apply_operator(index, V) -> L(k_index) V for V (n, m), which it must not change; mass (n,) the diagonal of M (real
    and positive when hermitian, else complex without zeros); exact_modes(index) -> (lambda (m,), U (n, m)) of the full
    solver, m >= n_bands, nearest the same target; phase(index, reference) -> (n,) factors exp(-j (k_index -
    k_reference) . r) at the position r of every unknown.

    Exact at the first and the last k, then Rayleigh-Ritz in the span of all exact modes at every other k, and a full
    solve at the k of the worst residual until all are <= tolerance or max_exact solves are done (default: no limit; the
    k above the tolerance then have converged False, with a warning). After each solve every k is evaluated again, also
    those that met the tolerance: a mode found next to them can show a band that they lacked. checkpoint() is called
    before every solve and evaluation; it cancels by raising.

    A band is missed without a sign when it is among the m modes of neither neighbouring exact solve, yet among the
    wanted ones between them: the basis then holds next to nothing of it, and all residuals can still be small. The same
    holds for a band that the full solver missed. To enter and leave unseen, a band must cross the margin between the
    farthest wanted and the farthest returned mode twice between two exact k. So let exact_modes return several modes
    more than wanted; |d omega / d k| <= c0 / (smallest index), without dispersion, tells how far a band can move. A
    count of the eigenvalues in an interval (the inertia of L - sigma M) is the only proof."""
    return _BandSweep(k_values, apply_operator, mass, exact_modes, phase, n_bands, target, tolerance, hermitian,
                      max_exact, checkpoint).run()


def bloch_basis_bytes(n_unknowns, modes_per_solve, n_exact) -> dict:
    """{'basis': the kept columns, 'solve': the temporaries of one extension or residual} [bytes] of solve_bands (memory
    estimates; the full solver and apply_operator add their own)."""
    column = 16 * int(n_unknowns)
    return {'basis': column * int(modes_per_solve) * int(n_exact),
            'solve': 6 * column * int(modes_per_solve)}


class _BandSweep:
    """State of one solve_bands call: the common basis Q as one block per exact solve (never copied to grow), the
    projected operator per k and the results so far."""

    def __init__(self, k_values, apply_operator, mass, exact_modes, phase, n_bands, target, tolerance, hermitian,
                 max_exact, checkpoint):
        if np.iscomplexobj(k_values):
            raise ValueError('bloch_basis: complex Bloch vectors (evanescent waves) have no unit phase')
        k_values = np.asarray(k_values, dtype=np.float64)
        if k_values.ndim not in (1, 2) or k_values.shape[0] == 0 or not np.isfinite(k_values).all():
            raise ValueError(f'bloch_basis: k_values must be finite, (nk,) or (nk, d), got shape {k_values.shape}')
        self.k_values = k_values.reshape(k_values.shape[0], -1)
        self.n_k = self.k_values.shape[0]
        self.hermitian = bool(hermitian)
        self.mass = self._checked_mass(mass)
        self.n_unknowns = self.mass.size
        self.root_mass = np.sqrt(np.abs(self.mass))[:, None]
        # weight whose square defines the inner product of the basis: M (hermitian) or 1
        self.weight = self.root_mass if self.hermitian else np.ones((1, 1))
        self.n_bands = int(n_bands)
        if not 1 <= self.n_bands <= self.n_unknowns:
            raise ValueError(f'bloch_basis: n_bands must be in 1 .. {self.n_unknowns}, got {n_bands!r}')
        self.tolerance = float(tolerance)
        if not 0.0 < self.tolerance < SPURIOUS_RESIDUAL:
            raise ValueError(f'bloch_basis: tolerance must be in (0, {SPURIOUS_RESIDUAL:g}), got {tolerance!r}')
        self.target = float(target) if self.hermitian else complex(target)
        if not math.isfinite(abs(self.target)):
            raise ValueError(f'bloch_basis: target must be finite, got {target!r}')
        self.max_exact = self.n_k if max_exact is None else int(max_exact)
        if self.max_exact < min(2, self.n_k):
            raise ValueError(f'bloch_basis: max_exact must be >= {min(2, self.n_k)} (the first and the last k), got '
                             f'{max_exact!r}')
        self.apply_operator = apply_operator
        self.exact_modes = exact_modes
        self.phase = phase
        self.checkpoint = checkpoint if checkpoint is not None else (lambda: None)

        self.blocks = []        # columns of Q, one (n, kept) array per exact solve that added any
        self.starts = [0]       # first column of every block, then the size of the basis
        self.basis_mass = np.zeros((0, 0), dtype=np.complex128)   # Q^H M Q, general only (hermitian: the identity)
        self.projected = [np.zeros((0, 0), dtype=np.complex128) for _ in range(self.n_k)]   # H_i of the blocks seen
        self.projected_blocks = [0] * self.n_k
        self.spans = {}         # exact index -> orthonormal span of its modes in the coordinates of Q
        self.guard_pairs = 1    # Ritz pairs checked behind the chosen ones
        self.largest = abs(self.target)
        shape = (self.n_k, self.n_bands)
        self.eigenvalues = np.full(shape, np.nan, dtype=np.float64 if self.hermitian else np.complex128)
        self.coordinates = [None] * self.n_k   # of the reported vectors in Q
        self.absolute = np.full(shape, np.inf)   # ||r|| / ||M u||
        self.radii = np.full(shape, np.inf)
        self.scores = np.full(self.n_k, np.inf)   # what the tolerance is asked of: the worst chosen or guard residual
        self.exact = np.zeros(self.n_k, dtype=bool)
        self.skipped = np.zeros(self.n_k, dtype=np.int64)

    def _checked_mass(self, mass):
        mass = np.asarray(mass)
        if mass.ndim != 1 or mass.size == 0 or not np.isfinite(mass).all():
            raise ValueError(f'bloch_basis: mass must be the finite diagonal (n,) of M, got shape {mass.shape}')
        if self.hermitian:
            if np.iscomplexobj(mass):
                if np.any(mass.imag != 0.0):
                    raise ValueError('bloch_basis: a complex mass is not Hermitian (hermitian=False)')
                mass = mass.real
            if not (mass > 0.0).all():
                raise ValueError('bloch_basis: hermitian needs a positive mass (hermitian=False without that)')
            return mass.astype(np.float64)
        if np.any(mass == 0.0):
            raise ValueError('bloch_basis: mass has zero entries: eliminate those unknowns first')
        return mass.astype(np.complex128)

    # ---- the greedy loop ----
    def run(self) -> BlochBands:
        self._check_phase()
        self._solve(0)
        if self.n_k > 1 and np.any(self.k_values[-1] != self.k_values[0]):   # a closed path ends on the same modes
            self._solve(self.n_k - 1)
        warnings = []
        while True:
            for index in np.flatnonzero(~self.exact):
                self.checkpoint()
                self._evaluate(int(index))
            open_points = np.flatnonzero(~self.exact & (self.scores > self.tolerance))
            if open_points.size == 0:
                break
            if self.exact.sum() >= self.max_exact:
                warnings.append(f'Bloch bands: {open_points.size} of {self.n_k} Bloch vectors stay above the relative '
                                f'residual {self.tolerance:g} (worst {self.scores[open_points].max():.2g}) after the '
                                f'limit of {self.max_exact} full solves')
                break
            self._solve(self._worst(open_points))
        residuals = self._relative(self.absolute, self.eigenvalues)
        exact_worst = residuals[self.exact].max()
        if exact_worst > self.tolerance:
            warnings.append(f'Bloch bands: the full solver itself leaves a relative residual of {exact_worst:.2g}, '
                            f'above the tolerance {self.tolerance:g}: lower its tolerance')
        scores = np.where(self.exact, residuals.max(axis=1), self.scores)
        return BlochBands(self.eigenvalues, residuals, self.radii, self.exact, scores <= self.tolerance, self.skipped,
                          self.starts[-1], warnings, self._vectors)

    def _worst(self, open_points) -> int:
        """The open k of the largest score; among equal ones (bands not found: inf) the farthest from an exact k."""
        scores = self.scores[open_points]
        ties = open_points[scores == scores.max()]
        gaps = np.abs(ties[:, None] - np.flatnonzero(self.exact)[None, :]).min(axis=1)
        return int(ties[np.argmax(gaps)])

    def _check_phase(self):
        """ValueError unless the phases have modulus 1 and factor, phase(i, 0) phase(0, j) = phase(i, j): the common
        basis rests on it."""
        last, middle = self.n_k - 1, self.n_k // 2
        there, back = self._phase(middle, 0), self._phase(0, last)
        error = np.max([np.max(np.abs(deviation)) for deviation in (   # np.max keeps a nan
            np.abs(there) - 1.0, np.abs(back) - 1.0, there * back - self._phase(middle, last),
            self._phase(last, 0) * back - 1.0)])
        if not error <= PHASE_TOLERANCE:
            raise ValueError('bloch_basis: phase(index, reference) must be exp(-j (k_index - k_reference) . r); its '
                             f'modulus or its product rule is off by {error:.2g}')

    def _phase(self, index, reference):
        factors = np.asarray(self.phase(index, reference))
        if factors.shape != (self.n_unknowns,):
            raise ValueError(f'bloch_basis: phase returned shape {factors.shape}, expected ({self.n_unknowns},)')
        return factors.astype(np.complex128)

    # ---- full solves and the basis ----
    def _solve(self, index):
        """Full solve at k_index: its modes join the basis, its n_bands nearest the target become the result."""
        self.checkpoint()
        values, modes = self.exact_modes(index)
        values, modes = np.asarray(values), np.asarray(modes)
        if (values.ndim != 1 or modes.shape != (self.n_unknowns, values.size)
                or not self.n_bands <= values.size <= self.n_unknowns):
            raise ValueError(f'bloch_basis: exact_modes({index}) returned {values.shape} eigenvalues and modes of '
                             f'shape {modes.shape}, expected at least {self.n_bands} modes of {self.n_unknowns} '
                             'unknowns')
        if not (np.isfinite(values).all() and np.isfinite(modes).all()):
            raise ValueError(f'bloch_basis: exact_modes({index}) returned values that are not finite')
        if self.hermitian and np.iscomplexobj(values):
            if np.max(np.abs(values.imag)) > HERMITIAN_TOLERANCE * np.max(np.abs(values)):
                raise ValueError(f'bloch_basis: exact_modes({index}) returned complex eigenvalues (hermitian=False)')
            values = values.real
        self.largest = max(self.largest, float(np.max(np.abs(values))))
        if self.largest == 0.0:
            raise ValueError('bloch_basis: the target and all exact eigenvalues are 0, so a residual has no scale: let '
                             'exact_modes return more modes')
        modes = np.conj(self._phase(index, 0))[:, None] * modes   # periodic part x the phase of k_0
        norms = np.linalg.norm(modes * self.weight, axis=0)
        if not (norms > 0.0).all():
            raise ValueError(f'bloch_basis: exact_modes({index}) returned a zero mode')
        coordinates = self._append(modes / norms)
        self.spans[index] = np.linalg.qr(coordinates)[0]
        self.guard_pairs = max(self.guard_pairs, values.size - self.n_bands)
        order = np.argsort(np.abs(values - self.target), kind='stable')[:self.n_bands]
        self.exact[index] = True
        self.skipped[index] = 0
        self._store(index, values[order], coordinates[:, order],
                    *self._residuals(index, self._phase(index, 0), values[order], coordinates[:, order]))
        self.projected[index] = None   # not needed any more

    def _store(self, index, values, coordinates, absolute, radii):
        order = np.argsort(np.real(values), kind='stable')
        self.eigenvalues[index] = values[order]
        self.coordinates[index] = coordinates[:, order]
        self.absolute[index] = absolute[order]
        self.radii[index] = radii[order]

    def _append(self, modes):
        """Append the directions of the unit columns `modes` (n, m; overwritten) that Q lacks as one block; returns
        their coordinates (basis size, m) in the longer Q."""
        coordinates = np.zeros((self.starts[-1], modes.shape[1]), dtype=np.complex128)
        for _ in range(2):   # classical Gram-Schmidt twice
            step = self._against_basis(modes * self.weight ** 2)
            self._subtract(modes, step)
            coordinates += step
        modes *= self.weight
        orthonormal, triangle = np.linalg.qr(modes)
        left, sizes, right = np.linalg.svd(triangle)
        right = right[:sizes.size]   # triangle (r, m), r = min(n, m) = sizes.size
        kept = sizes > RANK_TOLERANCE
        if not kept.any():
            return coordinates
        block = orthonormal @ left[:, kept]                      # orthonormal, scaled by the weight
        inner = sizes[kept][:, None] * right[kept]               # remainder = block @ inner
        # a remainder of 1e-10 is orthogonal to Q only to 1e-16 / 1e-10: once more after its normalisation
        step = self._against_basis(block * self.weight)
        self._subtract(block, step, self.weight)
        block, triangle = np.linalg.qr(block)
        coordinates = np.concatenate([coordinates + step @ inner, triangle @ inner])
        block /= self.weight
        if not self.hermitian:
            self._extend_mass(block)
        self.blocks.append(block)
        self.starts.append(self.starts[-1] + block.shape[1])
        return coordinates

    def _against_basis(self, columns):
        """Q^H columns, (basis size, m)."""
        if not self.blocks:
            return np.zeros((0, columns.shape[1]), dtype=np.complex128)
        adjoint = np.conj(columns).T   # the conjugate of the few columns, never of the basis
        return np.concatenate([np.conj(adjoint @ block).T for block in self.blocks])

    def _subtract(self, columns, coordinates, weight=1.0):
        """columns -= weight Q coordinates, in place."""
        for block, start in zip(self.blocks, self.starts):
            columns -= weight * (block @ coordinates[start:start + block.shape[1]])

    def _extend_mass(self, block):
        """Q^H M Q (independent of k: the phases cancel in a diagonal M) with the columns of a new block."""
        size, total = self.starts[-1], self.starts[-1] + block.shape[1]
        image = self.mass[:, None] * block
        extended = np.empty((total, total), dtype=np.complex128)
        extended[:size, :size] = self.basis_mass
        extended[:size, size:] = self._against_basis(image)
        adjoint = np.conj(block).T
        for old, start in zip(self.blocks, self.starts):
            extended[size:, start:start + old.shape[1]] = (adjoint * self.mass) @ old
        extended[size:, size:] = adjoint @ image
        self.basis_mass = extended

    def _combine(self, coordinates):
        """Q coordinates, (n, m); coordinates of an earlier, shorter Q use its blocks only."""
        columns = np.zeros((self.n_unknowns, coordinates.shape[1]), dtype=np.complex128)
        for block, start in zip(self.blocks, self.starts):
            if start >= coordinates.shape[0]:
                break
            columns += block @ coordinates[start:start + block.shape[1]]
        return columns

    def _vectors(self, index):
        if not -self.n_k <= index < self.n_k:
            raise IndexError(f'Bloch vector {index} of {self.n_k}')
        index %= self.n_k
        if self.coordinates[index] is None or not np.isfinite(self.eigenvalues[index]).all():
            raise ValueError(f'the bands at Bloch vector {index} were not found')
        return self._phase(index, 0)[:, None] * self._combine(self.coordinates[index])

    # ---- the projected problem at one k ----
    def _chunks(self, count):
        width = max(1, CHUNK_BYTES // (16 * self.n_unknowns))
        return [slice(start, min(start + width, count)) for start in range(0, count, width)]

    def _product(self, index, columns):
        """L(k_index) columns, checked."""
        image = np.asarray(self.apply_operator(index, columns))
        if image.shape != columns.shape:
            raise ValueError(f'bloch_basis: apply_operator returned shape {image.shape} for {columns.shape}')
        return image

    def _extend_projection(self, index, phase):
        """H = V^H L V of k_index with the blocks added since its last evaluation."""
        done, count = self.projected_blocks[index], len(self.blocks)
        if done == count:
            return
        size = self.starts[done]
        extended = np.empty((self.starts[-1], self.starts[-1]), dtype=np.complex128)
        extended[:size, :size] = self.projected[index]
        # hermitian: H[row, column] of the new columns and row <= column; general: every entry with a new row or column
        for column in range(done if self.hermitian else 0, count):
            if self.hermitian:
                rows = range(column + 1)
            else:
                rows = range(count) if column >= done else range(done, count)
            block, first = self.blocks[column], self.starts[column]
            for piece in self._chunks(block.shape[1]):
                # (conj(P) L P Q_c)^* = P (L P Q_c)^*, so that only this one small block is conjugated
                adjoint = phase[:, None] * np.conj(self._product(index, phase[:, None] * block[:, piece]))
                new = slice(first + piece.start, first + piece.stop)
                for row in rows:
                    extended[self.starts[row]:self.starts[row + 1], new] = np.conj(adjoint.T @ self.blocks[row]).T
            if self.hermitian:
                own = slice(first, self.starts[column + 1])
                diagonal = extended[own, own]
                error, scale = np.max(np.abs(diagonal - np.conj(diagonal).T)), np.max(np.abs(diagonal))
                if error > HERMITIAN_TOLERANCE * scale:
                    raise ValueError(f'bloch_basis: L(k) at Bloch vector {index} is not Hermitian (relative asymmetry '
                                     f'{error / scale:.2g}): use hermitian=False')
                extended[own, own] = 0.5 * (diagonal + np.conj(diagonal).T)
                extended[own, :first] = np.conj(extended[:first, own]).T
        if not np.isfinite(extended).all():
            raise ValueError(f'bloch_basis: L(k) at Bloch vector {index} gives values that are not finite')
        self.projected[index] = extended
        self.projected_blocks[index] = count

    def _ritz_pairs(self, index):
        """(theta (p,), Y (p, p)) of the projected problem, unit columns; None when Q^H M Q is singular (an indefinite
        M can do that to a poor basis)."""
        if self.hermitian:
            return np.linalg.eigh(self.projected[index])
        try:
            return np.linalg.eig(np.linalg.solve(self.basis_mass, self.projected[index]))
        except np.linalg.LinAlgError:
            return None

    def _residuals(self, index, phase, values, coordinates):
        """(||r|| / ||M u||, ||M^-1/2 r|| / ||M^1/2 u||) of the pairs (values, Q coordinates) at k_index; the roots
        are those of |M| when M is general."""
        absolute, radii = np.empty(values.size), np.empty(values.size)
        for piece in self._chunks(values.size):
            vectors = phase[:, None] * self._combine(coordinates[:, piece])
            image = self._product(index, vectors)
            weighted = self.mass[:, None] * vectors
            remainder = image - weighted * values[piece]
            absolute[piece] = np.linalg.norm(remainder, axis=0) / np.linalg.norm(weighted, axis=0)
            radii[piece] = (np.linalg.norm(remainder / self.root_mass, axis=0)
                            / np.linalg.norm(vectors * self.root_mass, axis=0))
        return absolute, radii

    def _relative(self, absolute, values):
        """Residuals relative to |lambda|, or to STATIC_FRACTION x the largest exact one near lambda = 0 (the static
        mode of a 2D structure at k = 0). inf where no band was found."""
        scale = np.maximum(np.nan_to_num(np.abs(values), nan=0.0), STATIC_FRACTION * self.largest)
        return absolute / scale

    def _partner_weights(self, index, vectors):
        """(p,) squared overlap of every Ritz vector with all modes of a neighbouring exact solve: the largest over the
        nearest exact k on either side in k_values and the nearest in distance (a grid of k has no path order)."""
        solved = np.flatnonzero(self.exact)
        distances = np.linalg.norm(self.k_values[solved] - self.k_values[index], axis=1)
        neighbours = {int(solved[np.argmin(distances)])}
        neighbours.update(int(side[pick]) for side, pick in ((solved[solved < index], -1), (solved[solved > index], 0))
                          if side.size)
        weights = np.zeros(vectors.shape[1])
        for neighbour in neighbours:
            span = self.spans[neighbour]
            overlap = np.conj(span).T @ vectors[:span.shape[0]]
            weights = np.maximum(weights, np.sum(overlap.real ** 2 + overlap.imag ** 2, axis=0))
        return weights

    def _evaluate(self, index):
        """Rayleigh-Ritz at k_index: the bands by the rules of the header, their residuals and the score."""
        phase = self._phase(index, 0)
        self._extend_projection(index, phase)
        pairs = self._ritz_pairs(index)
        self.eigenvalues[index] = np.nan
        self.absolute[index] = self.radii[index] = np.inf
        self.scores[index], self.skipped[index] = np.inf, 0
        self.coordinates[index] = None
        if pairs is None:
            return
        values, vectors = pairs
        distances = np.abs(values - self.target)
        order = np.argsort(distances, kind='stable')
        weights = self._partner_weights(index, vectors)
        chosen, absolute, radii = [], [], []
        position, skipped_weight = 0, 0.0
        while len(chosen) < self.n_bands and position < order.size:
            batch = order[position:position + self.n_bands - len(chosen)]
            position += batch.size
            batch_absolute, batch_radii = self._residuals(index, phase, values[batch], vectors[:, batch])
            hopeless = self._relative(batch_absolute, values[batch]) > SPURIOUS_RESIDUAL
            for pair, pair_absolute, pair_radius, bad in zip(batch, batch_absolute, batch_radii, hopeless):
                if bad and weights[pair] < PARTNER_WEIGHT and skipped_weight + weights[pair] < SKIPPED_WEIGHT:
                    skipped_weight += weights[pair]
                    self.skipped[index] += 1
                    continue
                chosen.append(pair)
                absolute.append(pair_absolute)
                radii.append(pair_radius)
        if len(chosen) < self.n_bands:
            return   # the basis holds too few bands here: scores stays inf
        chosen, absolute, radii = np.array(chosen), np.array(absolute), np.array(radii)
        self._store(index, values[chosen], vectors[:, chosen], absolute, radii)
        self.scores[index] = np.max(self._relative(absolute, values[chosen]))
        if self.scores[index] > self.tolerance:
            return
        guards = order[position:]
        guards = guards[weights[guards] >= PARTNER_WEIGHT][:self.guard_pairs]
        if guards.size:
            guard_absolute, guard_radii = self._residuals(index, phase, values[guards], vectors[:, guards])
            guard_residuals = self._relative(guard_absolute, values[guards])
            doubtful = ((guard_residuals > self.tolerance)
                        & (distances[guards] - guard_radii < distances[chosen].max()))
            if doubtful.any():
                self.scores[index] = np.max(guard_residuals[doubtful])
