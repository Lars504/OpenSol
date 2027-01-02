"""Reduced frequency sweep of a harmonic system that is no polynomial in omega: fixed matrices times any smooth
functions of omega plus a low-rank term of a few rows that changes freely with it (the waves of sound ports), trained
until the observed quantities, not only the residual, are right. Host numpy, scipy inside functions."""
# A(omega) x = b(omega), A = sum_k c_k(omega) X_k + Q U(omega) D(omega) U(omega)^H Q^T, Q the selection of `rows` (an
# unknown may stand there twice). BorderedHarmonicModel keeps the basis, sketch and Galerkin solve of
# fem.reduced_harmonic.ReducedHarmonicModel; what differs:
# - the low-rank term and the load are evaluated exactly at every frequency: W(omega) = U^H V[rows], V^H b(omega) kept
#   per frequency and extended with the basis.
# - derivatives at an expansion frequency w from 2 r + 1 operator values at w (1 + q SAMPLE_SPAN / r), q = -r .. r: the
#   Taylor coefficients of the polynomial through them, then the recursion of the moments on one factor. They only
#   choose directions: the snapshot x(w) is exact, the residual judges the rest. A cut-on between the samples costs
#   directions, never accuracy.
# - a residual of 1e-6 says little about a wave behind a wall of 100 dB: the amplitudes of each port and the norm of
#   each part of x are observed too. Their error at omega is |v - v'| <= C(omega) residual(omega), C the largest ratio
#   the earlier bases showed there against the present one (v_j - v) / residual_j; C x residual / |v| has to fall below
#   OUTPUT_TOLERANCE at every frequency. One full solve at the worst of them then checks that estimate; when it was too
#   low, the solve joins the basis, the estimate is raised by the factor it missed and training goes on.
# - an expansion costs about 1.3 direct solves: after max_points of them, or a third of the frequencies, the frequencies
#   still open are left to the caller to solve directly (info 'direct_frequencies').
import math
import time

import numpy as np

from .reduced_harmonic import (_TWO_PI, DEFLATION_TOLERANCE, ReducedHarmonicModel, VARYING_LOAD_CACHE_BYTES,
                               _checked_omegas)

OUTPUT_TOLERANCE = 1e-3     # relative error of the observed amplitudes: 0.009 dB
SAMPLE_SPAN = 0.06          # relative half width of the samples of a derivative
MIN_SAMPLES = 3             # r: samples on each side
MIN_FREQUENCIES = 6         # fewer are solved directly: three expansions and the check would be all of them
MAX_SHARE = 3               # expansions <= frequencies / MAX_SHARE
FIELD_ROWS = 32             # rows of the sketch a part of x is observed through
HISTORY_DROP = 5.0          # a basis whose residual was this much larger than the present one shows its error
SMALL_TERM = 0.25           # a term on fewer rows than this share of the unknowns is kept on them alone
MAX_DERIVATIVES = 8         # more from equidistant samples are rounding noise
_FIELD_SEED = 23


def expansion_limit(n_frequencies, max_points) -> int:
    """Most expansion frequencies of a sweep over n_frequencies different ones; the estimates read it too."""
    return min(int(max_points), max(3, int(n_frequencies) // MAX_SHARE))


class FrequencyState:
    """U (R, h), D (h,), the load (n,) at a frequency and its observed ports [(columns of U, weights, arriving, floor)]:
    amplitudes weights x U^H x - arriving, their error measured against max(norm, floor)."""
    __slots__ = ('vectors', 'strengths', 'load', 'ports')

    def __init__(self, vectors, strengths, load, ports=()):
        self.vectors, self.strengths, self.load, self.ports = vectors, strengths, load, ports


class _Term:
    """One fixed matrix on the rows and columns it touches (every one: the whole)."""

    def __init__(self, matrix, hermitian):
        matrix = matrix.tocsr()
        size = matrix.shape[0]
        self.hermitian = hermitian
        self.rows = self.columns = slice(None)
        rows = np.flatnonzero(np.diff(matrix.indptr))
        if rows.size < SMALL_TERM * size:
            columns = np.unique(matrix.indices)
            self.rows, self.columns, matrix = rows, columns, matrix[rows][:, columns].tocsr()
        self.matrix = matrix
        self.adjoint = None if hermitian else matrix.conj().T.tocsr()


class BorderedHarmonicModel(ReducedHarmonicModel):
    """Reduced model of the module header: terms [HarmonicTerm] (any coefficient(omega)), rows (R,) of the low-rank
    term, state_of(omega) -> FrequencyState, factorize(omega) -> factor of the whole A(omega) with solve_host; parts:
    slices of x whose norms are observed."""

    def __init__(self, terms, rows, state_of, factorize, parts=(), label=''):
        import scipy.sparse
        super().__init__(terms, (), factorize, label)
        self.rows, self.state_of = np.asarray(rows, dtype=np.int64), state_of
        count = self.rows.size
        self._place = scipy.sparse.csr_matrix((np.ones(count), (self.rows, np.arange(count))),
                                              shape=(self.n_unknowns, count))
        sketch = (scipy.sparse.identity(self.n_unknowns, format='csr') if self._sketch.exact
                  else self._sketch.matrix.tocsr())
        self._sketch_rows = (sketch @ self._place).tocsr()
        self._blocks = [_Term(term.matrix, hermitian) for term, hermitian in zip(self.terms, self._hermitian_terms)]
        self._block_sketches = [sketch[:, block.rows] if block.rows.__class__ is not slice else sketch
                                for block in self._blocks]
        generator = np.random.default_rng(_FIELD_SEED)
        self._fields = []           # (FIELD_ROWS, k) images of V, per observed part, on fixed random signs
        for part in parts:
            length = part.stop - part.start
            if length:
                places = generator.integers(0, FIELD_ROWS, length)
                signs = 2.0 * generator.integers(0, 2, length) - 1.0
                self._fields.append([scipy.sparse.csr_matrix((signs, (places, np.arange(part.start, part.stop))),
                                                             shape=(FIELD_ROWS, self.n_unknowns)),
                                     np.zeros((FIELD_ROWS, 0), dtype=np.complex128)])
        self._states, self._state_bytes = {}, 0
        self.direct_omegas = np.zeros(0)      # [rad/s] frequencies train left to a direct solve
        self._safety = 1.0
        self.back_solves = 0

    # ---- basis ----
    def _extend(self, vectors) -> int:
        """Orthonormalise the (n,) vectors against V and each other, project and sketch the kept ones as one block."""
        old = self.basis_size
        if old + len(vectors) > self._storage.shape[1]:
            grown = np.zeros((self.n_unknowns, max(16, 2 * old, old + len(vectors))), dtype=np.complex128)
            grown[:, :old] = self._storage[:, :old]
            self._storage = grown
        for vector in vectors:
            vector = np.array(vector, dtype=np.complex128).ravel()
            norm = float(np.linalg.norm(vector))
            if not (math.isfinite(norm) and norm > 0.0):
                continue
            basis = self.basis
            for _ in range(2):
                if self.basis_size:
                    vector -= basis @ np.conj(np.conj(vector) @ basis)
            remaining = float(np.linalg.norm(vector))
            if remaining > DEFLATION_TOLERANCE * norm:
                self._storage[:, self.basis_size] = vector / remaining
                self.basis_size += 1
        size = self.basis_size
        if size == old:
            return 0
        basis, added = self.basis, self._storage[:, old:size]
        for index, block in enumerate(self._blocks):
            image = block.matrix @ added[block.columns]
            reduced = np.zeros((size, size), dtype=np.complex128)
            reduced[:old, :old] = self._reduced_terms[index]
            reduced[:, old:] = np.conj(np.conj(image.T) @ basis[block.rows]).T                        # V^H X N
            if old:
                reduced[old:, :old] = (np.conj(reduced[:old, old:].T) if block.hermitian else
                                       np.conj((block.adjoint @ added[block.rows]).T) @ basis[block.columns][:, :old])
            self._reduced_terms[index] = reduced
            self._sketched_terms[index] = np.hstack((self._sketched_terms[index], self._block_sketches[index] @ image))
        for field in self._fields:
            field[1] = np.hstack((field[1], field[0] @ added))
        return size - old

    # ---- per frequency ----
    def _state(self, omega) -> dict:
        """The FrequencyState at omega, its sketches and its projections on the present basis; kept (the vectors within
        VARYING_LOAD_CACHE_BYTES)."""
        omega = float(omega)
        kept, state = self._states.get(omega), None
        if kept is None:
            state = self.state_of(omega)
            filled = np.flatnonzero(state.load)
            load = filled, state.load[filled]
            kept = self._states[omega] = {
                'strengths': state.strengths, 'ports': state.ports, 'vectors': None, 'load': None,
                'sketched_vectors': self._sketch_rows @ state.vectors, 'sketched_load': self._sketch(state.load),
                'waves': np.zeros((state.strengths.size, 0), dtype=np.complex128),
                'projected_load': np.zeros(0, dtype=np.complex128)}
            size = state.vectors.nbytes + sum(part.nbytes for part in load)
            if self._state_bytes + size <= VARYING_LOAD_CACHE_BYTES:
                self._state_bytes += size
                kept['vectors'], kept['load'] = state.vectors, load
        done = kept['projected_load'].size
        if done < self.basis_size:
            vectors, load = kept['vectors'], kept['load']
            if vectors is None:
                state = self.state_of(omega) if state is None else state
                filled = np.flatnonzero(state.load)
                vectors, load = state.vectors, (filled, state.load[filled])
            new = self.basis[:, done:]
            kept['waves'] = np.hstack((kept['waves'], np.conj(vectors).T @ new[self.rows]))
            kept['projected_load'] = np.append(kept['projected_load'], np.conj(np.conj(load[1]) @ new[load[0]]))
        return kept

    def load(self, omega) -> np.ndarray:
        return np.asarray(self.state_of(float(omega)).load, dtype=np.complex128)

    def _reduced_operators(self, omegas) -> np.ndarray:
        operators = super()._reduced_operators(omegas)
        for row, omega in enumerate(omegas):
            state = self._state(omega)
            operators[row] += np.conj(state['waves']).T @ (state['strengths'][:, None] * state['waves'])
        return operators

    def _reduced_rhs(self, omegas) -> np.ndarray:
        return np.array([self._state(omega)['projected_load'] for omega in omegas])

    def residuals(self, omegas, coordinates=None) -> np.ndarray:
        """As ReducedHarmonicModel.residuals, the low-rank term included."""
        omegas = _checked_omegas(omegas)
        coordinates = self.reduced_coordinates(omegas) if coordinates is None else coordinates
        weights = np.array([self._coefficients(term.coefficient, omegas) for term in self.terms])
        result = np.zeros(omegas.size)
        residual = sum(weights[index][:, None] * (coordinates @ sketched.T)
                       for index, sketched in enumerate(self._sketched_terms))
        for row, omega in enumerate(omegas):
            state = self._state(omega)
            strength = state['strengths'] * (state['waves'] @ coordinates[row])
            own = residual[row] + state['sketched_vectors'] @ strength - state['sketched_load']
            scale = float(np.linalg.norm(state['sketched_load']))
            result[row] = float(np.linalg.norm(own)) / scale if scale > 0.0 else 0.0
        return result

    # ---- observed quantities ----
    @staticmethod
    def _port_values(ports, waves) -> list:
        return [weights * waves[columns] - arriving for columns, weights, arriving, _ in ports]

    def _observed(self, omegas, coordinates) -> tuple:
        """([(m, width) values of each observed port and part], [(m,) their floors])."""
        ports, floors = [], []
        for omega, own in zip(omegas, coordinates):
            state = self._state(omega)
            ports.append(self._port_values(state['ports'], state['waves'] @ own))
            floors.append([floor for *_, floor in state['ports']])
        values = [np.array(group) for group in zip(*ports)] + [coordinates @ field[1].T for field in self._fields]
        limits = [np.array(group) for group in zip(*floors)] + [np.zeros(len(omegas)) for _ in self._fields]
        return values, limits

    def _predicted_errors(self, history) -> np.ndarray:
        """(m,) estimated relative error of the observed quantities of the last entry of history (module header)."""
        residuals, values, floors = history[-1]
        errors = np.zeros(residuals.size)
        for group, (value, floor) in enumerate(zip(values, floors)):
            constant = np.zeros(residuals.size)
            for earlier, old, _ in history[:-1]:
                shown = earlier > HISTORY_DROP * residuals
                change = np.linalg.norm(old[group] - value, axis=1)
                constant[shown] = np.maximum(constant[shown], change[shown] / earlier[shown])
            constant[constant == 0.0] = constant.max(initial=0.0)
            size = np.maximum(np.linalg.norm(value, axis=1), floor)
            errors = np.maximum(errors, np.divide(constant * residuals, size, out=np.zeros_like(size),
                                                  where=size > 0.0))
        return self._safety * errors

    def _observed_error(self, omega, exact) -> tuple:
        """(relative error of the observed quantities, of x) at omega against the full solution."""
        coordinates = self.reduced_coordinates([omega])
        values, floors = self._observed([omega], coordinates)
        state = self.state_of(float(omega))
        truth = (self._port_values(state.ports, np.conj(state.vectors).T @ exact[self.rows])
                 + [field[0] @ exact for field in self._fields])
        error = 0.0
        for value, floor, own in zip(values, floors, truth):
            size = max(float(np.linalg.norm(own)), float(floor[0]))
            if size > 0.0:
                error = max(error, float(np.linalg.norm(value[0] - own)) / size)
        scale = float(np.linalg.norm(exact))
        return error, float(np.linalg.norm(self.basis @ coordinates[0] - exact)) / scale if scale else 0.0

    # ---- expansions ----
    def _solved(self, factor, rhs) -> np.ndarray:
        self.back_solves += 1
        return np.asarray(factor.solve_host(rhs), dtype=np.complex128)

    def _snapshot(self, omega) -> tuple:
        """(factor, x(omega)) of a full solve."""
        factor = self.factorize(float(omega))
        self.factorizations += 1
        return factor, self._solved(factor, self.load(omega))

    def expand(self, omega, moments=0, solved=None) -> int:
        """Add x(omega) and `moments` derivatives of it (module header; MAX_DERIVATIVES at most); solved: the (factor,
        x) of a full solve there."""
        omega = float(omega)
        factor, snapshot = self._snapshot(omega) if solved is None else solved
        self.expansion_omegas.append(omega)
        return self._extend([snapshot] + self._derivatives(omega, factor, snapshot, min(int(moments),
                                                                                                MAX_DERIVATIVES)))

    def _derivatives(self, omega, factor, snapshot, moments) -> list:
        """Taylor vectors x_1 .. x_moments of x in (omega' - omega) / step."""
        if not moments or not np.any(snapshot):
            return []
        side = max(MIN_SAMPLES, (moments + 1) // 2)
        places = np.arange(-side, side + 1)
        taylor = np.linalg.inv(np.vander(places.astype(float), increasing=True))       # values -> coefficients
        omegas = omega * (1.0 + places * SAMPLE_SPAN / side)
        states = [self.state_of(float(one)) for one in omegas]
        weights = np.array([self._coefficients(term.coefficient, omegas) for term in self.terms]).T
        weights, loads = taylor @ weights, taylor @ np.array([state.load for state in states])
        used = np.abs(weights).max(axis=1) if weights.size else np.zeros(places.size)

        def products(vector) -> np.ndarray:
            """(orders, n) Taylor coefficients of A(omega') vector."""
            result = np.zeros((places.size, self.n_unknowns), dtype=np.complex128)
            for index, block in enumerate(self._blocks):
                image = block.matrix @ vector[block.columns]
                for order in np.flatnonzero(used > 0.0):
                    if weights[order, index] != 0.0:
                        result[order, block.rows] += weights[order, index] * image
            own = vector[self.rows]
            rows = np.array([state.vectors @ (state.strengths * (np.conj(state.vectors).T @ own)) for state in states])
            return result + (self._place @ (taylor @ rows).T).T

        vectors, images = [snapshot], []
        for order in range(1, moments + 1):
            images.append(products(vectors[-1]))
            rhs = loads[order] - sum(images[step][order - step] for step in range(order))
            vectors.append(self._solved(factor, rhs))
        return vectors[1:]

    # ---- the sweep ----
    def train(self, omegas, tolerance=1e-6, moments=4, max_points=40, verify=True) -> dict:
        """Greedy training over omegas [rad/s] to the residual tolerance and OUTPUT_TOLERANCE (module header); info
        'direct_frequencies' [Hz]: those left to a direct solve."""
        started = time.perf_counter()
        omegas = _checked_omegas(omegas)
        tolerance, moments, max_points = float(tolerance), int(moments), int(max_points)
        if not tolerance > 0.0 or moments < 0 or max_points < 1:
            raise ValueError(f'reduced sweep needs tolerance > 0, moments >= 0 and max_points >= 1, got {tolerance}, '
                             f'{moments}, {max_points}')
        distinct = np.unique(omegas)
        limit = expansion_limit(distinct.size, max_points)
        middle = float(distinct[int(np.argmin(np.abs(distinct - 0.5 * (distinct[0] + distinct[-1]))))])
        for omega in (float(distinct[0]), float(distinct[-1])):
            self.expand(omega, moments)
        history, upcoming, verified, checked_at = [], middle, (math.nan, math.nan), math.nan
        while True:
            coordinates = self.reduced_coordinates(distinct)
            history.append((self.residuals(distinct, coordinates), *self._observed(distinct, coordinates)))
            residuals, errors = history[-1][0], self._predicted_errors(history)
            fresh = ~np.isin(distinct, self.expansion_omegas)
            score = np.where(fresh, np.maximum(residuals / tolerance, errors / OUTPUT_TOLERANCE), 0.0)
            worst, solved = int(np.argmax(score)), None
            if upcoming is not None:
                target, upcoming = upcoming, None
            elif score[worst] > 1.0:
                target = float(distinct[worst])
            elif not (verify and fresh.any()):
                break
            else:
                target = float(distinct[worst])
                solved = self._snapshot(target)
                verified, checked_at = self._observed_error(target, solved[1]), target
                if verified[0] <= OUTPUT_TOLERANCE:
                    break
                self._safety *= max(2.0, verified[0] / max(float(errors[worst]), 1e-300))
            if len(self.expansion_omegas) >= limit:
                score = np.where(fresh, np.maximum(residuals / tolerance, self._predicted_errors(history)
                                                   / OUTPUT_TOLERANCE), 0.0)
                break
            self.expand(target, moments, solved)
        open_ones = score > 1.0
        if open_ones.any():
            self.warnings.append(
                f'{int(open_ones.sum())} of {distinct.size} frequencies are solved directly: '
                f'{len(self.expansion_omegas)} expansion frequencies did not reach the tolerance there, and more would '
                'cost as much as they save (very many sharp resonances in the band?)')
        info = self._finish('adaptive', distinct, np.where(open_ones, 0.0, residuals), tolerance, True, False, started)
        self.direct_omegas = distinct[open_ones]
        info.update(n_frequencies=int(omegas.size), verified_error=float(verified[1]),
                    worst_frequency=checked_at / _TWO_PI,
                    output_error=float(np.max(np.where(open_ones | ~fresh, 0.0, errors), initial=0.0)),
                    verified_output_error=float(verified[0]),
                    direct_frequencies=(distinct[open_ones] / _TWO_PI).tolist())
        return info
