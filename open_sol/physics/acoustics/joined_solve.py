"""Joined solves of the frequency-domain pressure acoustics: the periodic (Bloch) ties of a unit cell and the bordered
rows of the sound ports put onto the matrix of a frequency, of the fluid alone (JoinedSystem, mixed into the acoustic
fem.harmonic systems) or of fluid and solid (structure_coupling), solved per frequency or through one reduced model of
the sweep. Host numpy, scipy inside functions."""
# A = the matrix on the free unknowns. Ties x = P x_r (fem.dofs: a dof on a hi side is its partner times e^{-j k L}),
# the test functions carry the conjugate phase: A_r = P^H A P. Ports add sum_h D_h u_h u_h^H (sound_ports header)
# through one border unknown per port wave instead of a dense block on the face:
#   [[P^H A P, P^H U], [(P^H U)^H, -E]] [x_r; y] = [P^H f; 0],   E = 1 / D,   y = E^-1 U^H x.
# A is complex symmetric, so the joined matrix is when P and U are real: always without a Bloch phase (the waves of a
# duct are real), and on a cell whose phases are +-1, where the waves of orders k_t and -k_t decay alike and are taken
# as their real sum and difference (real_waves). Any other phase needs a general LU: twice the entries of an LDL^T on
# MUMPS, PARDISO and cuDSS; host SuperLU is a general LU in both cases. Every pattern stays the same over a sweep while
# the number of port waves does, so orders and analyses are reused.
# JoinedPencil: A = sum_k c_k(omega) X_k with fixed X_k, and an entry between dofs s_r and s_c periods beyond their
# masters carries e^{-j (s_c - s_r) k L}, so P^H A P = sum_k c_k sum_d e^{-j d k L} X_k,d: fixed matrices again, those
# of d != 0 only on the elements at the periodic sides. A frequency adds their values up on one kept pattern.
# JoinedSweep (sweep_method 'adaptive'): the same split handed to fem.reduced_bordered.BorderedHarmonicModel, the ports
# as its low-rank term, both sides scaled by R = (sum_k |c_k diag X_k|)^-1/2 at the middle frequency (displacements and
# pressures differ by many orders: an unscaled residual would watch one of them). Its records are those of a direct
# solve: x = R V y goes the way a factor's solution goes. The orders listed at the top frequency stay for the whole
# plan (CellTerms.frozen), also where a derivative is sampled above it.
import math
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, replace

import numpy as np

from ...fem.dissection import expect_order
from ...fem.dofs import bloch_prolongation
from ...fem.reduced_harmonic import HarmonicTerm, PowerCoefficient

REAL_PHASE_SLACK = 1e-12       # rad: k L this close to a multiple of pi is one (the matrix then stays symmetric)
REAL_WAVE_RTOL = 1e-10         # imaginary part of a combined port wave, x its largest entry, that counts as 0
SPLIT_RTOL = 1e-10             # a split matrix times a vector against the assembled one, relative
_PROBE_SEED = 5


@dataclass(frozen=True, eq=False)
class TiePhases:
    """k L [rad] per periodic axis; real: every one a multiple of pi, `whole` the multiples."""
    angles: np.ndarray
    whole: np.ndarray
    real: bool

    def of(self, steps) -> np.ndarray:
        """e^{-j steps k L} of integer period counts (..., axes); +-1 exactly (float64) where the phases are real."""
        if self.real:
            return np.where((steps @ self.whole) % 2, -1.0, 1.0)
        return np.exp(-1j * (steps @ self.angles))


class PeriodicTies:
    """Ties of the dofs of one map across the periodic axes, for any Bloch wave vector: cell_of(wavenumbers) gives a
    mechanics bloch3d.BlochCell3D of the map, asked once per axis at a phase of one radian, from which the number of
    periods each dof lies beyond its master is read."""

    def __init__(self, cell_of, periodic):
        self.periodic = tuple(bool(value) for value in periodic)
        self.master, self.extents, steps = None, None, []
        for axis, wraps in enumerate(self.periodic):
            if not wraps:
                continue
            if self.extents is None:
                self.extents = np.asarray(cell_of((0.0,) * len(self.periodic)).extents, dtype=np.float64)
            wavenumbers = [0.0] * len(self.periodic)
            wavenumbers[axis] = 1.0 / self.extents[axis]
            cell = cell_of(tuple(wavenumbers))
            self.master = cell.master
            steps.append(np.rint(-np.angle(cell.phase)).astype(np.int64))
        if self.master is None:
            raise ValueError('PeriodicTies needs a periodic axis')
        self.steps = np.stack(steps, axis=1)                                       # (n, number of periodic axes)
        self.axes = [axis for axis, wraps in enumerate(self.periodic) if wraps]

    def repeated(self, components) -> 'PeriodicTies':
        """The same ties of `components` unknowns per dof, interleaved (the displacement of a solid)."""
        ties = copy(self)
        ties.master = (components * self.master[:, None] + np.arange(components)).reshape(-1)
        ties.steps = np.repeat(self.steps, components, axis=0)
        return ties

    def phases(self, wave_vector) -> TiePhases:
        """TiePhases of a Bloch wave vector [rad/m]."""
        angles = np.array([float(wave_vector[axis]) * self.extents[axis] for axis in self.axes])
        whole = np.rint(angles / math.pi)
        near = np.abs(angles - whole * math.pi) <= REAL_PHASE_SLACK * np.maximum(1.0, np.abs(angles))
        return TiePhases(angles, whole.astype(np.int64), bool(near.all()))

    def columns(self, free) -> tuple:
        """(columns: the free masters, row_of: the column of each free dof, -1 tied to a dof held at 0) of a bool mask
        over the dofs."""
        columns, prolongation = bloch_prolongation(self.master, np.ones(self.master.size), free)
        row_of = np.full(self.master.size, -1, dtype=np.int64)
        row_of[np.diff(prolongation.indptr) > 0] = prolongation.indices
        return columns, row_of[np.flatnonzero(free)]

    def check_held(self, fixed, values, phases, label) -> None:
        """ValueError where the values (complex) held at the dofs `fixed` do not carry the phase of their ties, or a
        value other than 0 is held on one side alone."""
        held = np.zeros(self.master.size, dtype=np.complex128)
        held[fixed] = values
        if not np.any(held):
            return
        group = np.zeros(self.master.size, dtype=bool)         # masters of a group with a held dof
        group[self.master[fixed]] = True
        tied, phase = np.flatnonzero(group[self.master]), phases.of(self.steps)
        reference = np.zeros(self.master.size, dtype=np.complex128)
        reference[self.master[fixed]] = held[fixed] * np.conj(phase[fixed])
        wrong = np.abs(held[tied] - phase[tied] * reference[self.master[tied]]) > 1e-9 * np.abs(held).max()
        if wrong.any():
            raise ValueError(f'{label}: a value held on both periodic sides does not carry the phase step exp(-j k L) '
                             'of the cell: hold it away from the periodic faces, or give it that phase along them')


@dataclass(frozen=True, eq=False)
class PortBlock:
    """Waves of one port: rows (m,) int64 system dofs of its face, vectors u (m, h), compliance E = 1 / D (h,)."""
    rows: np.ndarray
    vectors: np.ndarray
    compliance: np.ndarray


def real_waves(block):
    """The PortBlock with real vectors where its waves are real or come in pairs of equal compliance, one the conjugate
    of the other: (u + u*) / sqrt 2 and (u - u*) / (j sqrt 2) span the same term; None where a wave has no partner."""
    vectors, compliance = block.vectors, block.compliance
    if not np.iscomplexobj(vectors):
        return block
    slack = REAL_WAVE_RTOL * max(float(np.abs(vectors).max(initial=0.0)), 1e-300)
    waiting = list(range(vectors.shape[1]))
    result = np.empty(vectors.shape)
    while waiting:
        index = waiting.pop(0)
        wave = vectors[:, index]
        if np.abs(wave.imag).max() <= slack:
            result[:, index] = wave.real
            continue
        partner = next((other for other in waiting
                        if abs(compliance[other] - compliance[index]) <= REAL_WAVE_RTOL * abs(compliance[index])
                        and np.abs(vectors[:, other] - np.conj(wave)).max() <= slack), None)
        if partner is None:
            return None
        waiting.remove(partner)
        result[:, index], result[:, partner] = math.sqrt(2.0) * wave.real, math.sqrt(2.0) * wave.imag
    return replace(block, vectors=result)


class _Face:
    """The rows a port's face takes in a JoinedPencil: its free unknowns tied onto their masters."""

    def __init__(self, pencil, unknowns):
        import scipy.sparse
        targets = pencil.row_of[unknowns]
        if np.any(targets < 0):
            raise RuntimeError('a sound port lies on an unknown tied to a held one')
        self.rows, place = np.unique(targets, return_inverse=True)
        self.steps = None if pencil.steps is None else pencil.steps[unknowns]
        self.selection = scipy.sparse.csr_matrix((np.ones(unknowns.size), (place, np.arange(unknowns.size))),
                                                 shape=(self.rows.size, unknowns.size))

    def tied(self, vectors, phases) -> np.ndarray:
        """(rows, h) P^H U of the vectors over the face's unknowns."""
        if self.steps is not None:
            vectors = np.conj(phases.of(self.steps))[:, None] * vectors
        return self.selection @ vectors


class JoinedPencil:
    """The joined matrix on one kept pattern (module header): blocks [(CSR, coefficient(omega), first row, first
    column)] of the n_free free unknowns, those of equal PowerCoefficient added up; ties (row_of, steps, number of
    rows) of the free unknowns or None; faces: the free unknowns of each port's face."""

    def __init__(self, blocks, n_free, ties=None, faces=(), symmetric=True):
        self.n_free, self.symmetric = int(n_free), bool(symmetric)
        self.row_of, self.steps, self.n_rows = ((np.arange(self.n_free), None, self.n_free) if ties is None else ties)
        self._kept = None if np.all(self.row_of >= 0) else np.flatnonzero(self.row_of >= 0)
        self.faces = [_Face(self, np.asarray(unknowns)) for unknowns in faces]
        groups = {}
        for matrix, coefficient, first_row, first_column in blocks:
            entries = matrix.tocoo()
            key = coefficient if isinstance(coefficient, PowerCoefficient) else id(coefficient)
            groups.setdefault(key, (coefficient, []))[1].append((entries.row.astype(np.int64) + first_row,
                                                                 entries.col.astype(np.int64) + first_column,
                                                                 entries.data))
        self.parts = []                # [(coefficient, step difference (axes,) or None, CSR)]
        for coefficient, pieces in groups.values():
            self._split(coefficient, *(np.concatenate(column) for column in zip(*pieces)))
        self._align()
        self._border = None            # ((waves per port), indices, indptr, order of the values, diagonal)

    def _split(self, coefficient, row, column, values) -> None:
        import scipy.sparse
        shape = (self.n_rows, self.n_rows)

        def add(chosen, difference):
            matrix = scipy.sparse.coo_matrix((values[chosen], (self.row_of[row[chosen]], self.row_of[column[chosen]])),
                                             shape=shape).tocsr()
            matrix.sum_duplicates()
            self.parts.append((coefficient, difference, matrix))
        stays = (self.row_of[row] >= 0) & (self.row_of[column] >= 0)
        if self.steps is None:
            add(stays, None)
            return
        beyond = self.steps.any(axis=1)
        near = np.flatnonzero(stays & (beyond[row] | beyond[column]))
        differences = self.steps[column[near]] - self.steps[row[near]]
        moved = differences.any(axis=1)
        stays[near[moved]] = False
        add(stays, None)
        if moved.any():
            kinds, kind = np.unique(differences[moved], axis=0, return_inverse=True)
            for index, difference in enumerate(kinds):
                add(near[moved][kind.ravel() == index], difference)

    def _align(self) -> None:
        """The union pattern of the parts and the places of their entries in it."""
        import scipy.sparse
        largest = max((matrix for *_, matrix in self.parts), key=lambda matrix: matrix.nnz)
        others = [matrix for *_, matrix in self.parts
                  if matrix.nnz and not (np.array_equal(matrix.indptr, largest.indptr)
                                         and np.array_equal(matrix.indices, largest.indices))]
        union = largest
        if others:
            entries = [matrix.tocoo() for matrix in (largest, *others)]
            row, column = (np.concatenate([getattr(one, name) for one in entries]) for name in ('row', 'col'))
            union = scipy.sparse.coo_matrix((np.ones(row.size), (row, column)), shape=largest.shape).tocsr()
            union.sum_duplicates()

        def keys(matrix):
            return np.repeat(np.arange(self.n_rows, dtype=np.int64), np.diff(matrix.indptr)) * self.n_rows \
                + matrix.indices
        union_keys = keys(union)
        self.indices, self.indptr = union.indices, union.indptr
        self._places = [None if matrix.nnz == union.nnz else np.searchsorted(union_keys, keys(matrix))
                        for *_, matrix in self.parts]
        diagonal = np.arange(self.n_rows, dtype=np.int64) * (self.n_rows + 1)
        place = np.minimum(np.searchsorted(union_keys, diagonal), union_keys.size - 1)
        if not np.array_equal(union_keys[place], diagonal):
            raise ValueError('the joined system has unknowns without a diagonal entry')
        self._diagonal = place

    # ---- a frequency ----
    def _weights(self, omega, phases) -> list:
        return [complex(coefficient(float(omega))) * (1.0 if difference is None else phases.of(difference))
                for coefficient, difference, _ in self.parts]

    def values(self, omega, phases=None) -> np.ndarray:
        """Complex entries of P^H A(omega) P on the kept pattern."""
        data = np.zeros(self.indices.size, dtype=np.complex128)
        for weight, place, (_, _, matrix) in zip(self._weights(omega, phases), self._places, self.parts):
            if place is None:
                data += weight * matrix.data
            else:
                data[place] += weight * matrix.data   # a canonical CSR: every place once
        return data

    def matrix(self, omega, phases=None, waves=()) -> tuple:
        """(CSR of the joined matrix, its symmetry, row scale |diagonal|^-1/2) at omega; waves [(U (rows of the face,
        h), compliance E (h,))] per face."""
        import scipy.sparse
        data, indices, indptr, place, size = self.values(omega, phases), self.indices, self.indptr, self._diagonal, \
            self.n_rows
        symmetric = self.symmetric and (phases is None or phases.real)
        if len(waves):
            symmetric = symmetric and not any(np.iscomplexobj(vectors) for vectors, _ in waves)
            indices, indptr, order, place = self._bordered(tuple(vectors.shape[1] for vectors, _ in waves))
            data = np.concatenate([data] + [np.ravel(vectors) for vectors, _ in waves]
                                  + [np.ravel(np.conj(vectors)) for vectors, _ in waves]
                                  + [-np.asarray(compliance) for _, compliance in waves])[order]
            size = indptr.size - 1
        diagonal = np.abs(data[place])
        positive = diagonal > 0.0
        if not positive.any():
            raise ValueError('the joined system has a zero diagonal')
        diagonal[~positive] = diagonal[positive].min()   # equilibration only (a zero pivot is the factor's business)
        return (scipy.sparse.csr_matrix((data, indices, indptr), shape=(size, size)), symmetric,
                1.0 / np.sqrt(diagonal))

    def _bordered(self, counts) -> tuple:
        """(indices, indptr, order of [entries | U | U^H | -E], diagonal places) with counts waves per face, kept."""
        if self._border is None or self._border[0] != counts:
            import scipy.sparse
            row = [np.repeat(np.arange(self.n_rows), np.diff(self.indptr))]
            column, first, total = [self.indices], self.n_rows, self.n_rows + sum(counts)
            borders = []
            for face, count in zip(self.faces, counts):
                borders.append((np.repeat(face.rows, count), np.tile(np.arange(first, first + count), face.rows.size)))
                first += count
            corner = np.arange(self.n_rows, total)
            row += [inner for inner, _ in borders] + [outer for _, outer in borders] + [corner]
            column += [outer for _, outer in borders] + [inner for inner, _ in borders] + [corner]
            row, column = np.concatenate(row), np.concatenate(column)
            pattern = scipy.sparse.coo_matrix((np.arange(row.size), (row, column)), shape=(total, total)).tocsr()
            pattern.sort_indices()
            order = pattern.data.astype(np.int64)
            place = np.empty(row.size, dtype=np.int64)
            place[order] = np.arange(row.size)
            self._border = (counts, pattern.indices, pattern.indptr, order,
                            place[np.concatenate([self._diagonal, np.arange(row.size - corner.size, row.size)])])
        return self._border[1:]

    def waves(self, blocks, phases) -> list:
        """[(U on the rows of the face, E)] of the PortBlocks of the faces."""
        return [(face.tied(block.vectors, phases), block.compliance) for face, block in zip(self.faces, blocks)]

    def gather(self, rhs, phases) -> np.ndarray:
        """P^H rhs."""
        if self.steps is None:
            return rhs
        values, rows = self._phased(rhs, phases, conjugate=True), self.row_of
        if self._kept is not None:
            values, rows = values[self._kept], rows[self._kept]
        return (np.bincount(rows, values.real, minlength=self.n_rows)
                + 1j * np.bincount(rows, values.imag, minlength=self.n_rows))

    def spread(self, solution, phases) -> np.ndarray:
        """The free unknowns x = P x_r."""
        if self.steps is None:
            return solution
        spread = solution[self.row_of]
        if self._kept is not None:
            spread[self.row_of < 0] = 0.0
        return self._phased(spread, phases)

    def _phased(self, values, phases, conjugate=False) -> np.ndarray:
        values = np.array(values, dtype=np.complex128)
        beyond = np.flatnonzero(self.steps.any(axis=1))
        phase = phases.of(self.steps[beyond])
        values[beyond] *= np.conj(phase) if conjugate else phase
        return values

    def diagonal_scale(self, omega) -> np.ndarray:
        """(sum |c_k diag X_k|)^-1/2 at omega."""
        total = np.zeros(self.n_rows)
        for coefficient, _, matrix in self.parts:
            total += np.abs(coefficient(float(omega))) * np.abs(matrix.diagonal())
        return 1.0 / np.sqrt(np.where(total > 0.0, total, total[total > 0.0].min()))

    def reduced_terms(self, phases_of, scale) -> list:
        """fem.reduced_harmonic HarmonicTerms of R P^H A P R (phases_of(omega) -> TiePhases or None)."""
        import scipy.sparse
        diagonal, terms = scipy.sparse.diags(scale), []
        for coefficient, difference, matrix in self.parts:
            if not np.any(matrix.data):
                continue
            weight = coefficient if difference is None else _PhasedCoefficient(coefficient, difference, phases_of)
            terms.append(HarmonicTerm((diagonal @ matrix @ diagonal).tocsr(), weight))
        return terms


@dataclass(frozen=True, eq=False)
class _PhasedCoefficient:
    """coefficient(omega) x the phase of a step difference between two cells."""
    coefficient: object
    difference: np.ndarray
    phases_of: object

    def __call__(self, omega) -> complex:
        return complex(self.coefficient(omega) * self.phases_of(omega).of(self.difference))


class JoinedSweep:
    """One reduced model of a joined system over a sweep (module header). cell: its CellTerms or None; rhs_of(omega):
    the loads over the free unknowns; factor_of(omega): (factor of the joined matrix, its border rows);
    assembled_product(omega, x): A(omega) x over the free unknowns from the matrices as assembled (check_split);
    border_scale: the ports' term x this on the pencil's rows; pressure_of(omega): pressure [Pa] per fluid unknown;
    part_rows: the slices of the rows whose norms are observed."""

    def __init__(self, pencil, cell, rhs_of, factor_of, assembled_product, part_rows, label, border_scale=1.0,
                 pressure_of=lambda omega: 1.0):
        self.pencil, self.cell, self.label = pencil, cell, label
        self.rhs_of, self.factor_of, self.assembled_product = rhs_of, factor_of, assembled_product
        self.part_rows, self.border_scale, self.pressure_of = part_rows, border_scale, pressure_of
        self.info, self._direct, self._coordinates = None, frozenset(), {}

    def _phases(self, omega):
        return None if self.cell is None else self.cell.phases(omega)

    def plan(self, omegas, options) -> dict:
        """Train the model over angular frequencies omegas [rad/s]; returns its info (fem.reduced_bordered)."""
        from ...fem.reduced_bordered import MIN_FREQUENCIES, BorderedHarmonicModel
        omegas = np.asarray(omegas, dtype=np.float64).ravel()
        distinct = np.unique(omegas)
        if distinct.size < MIN_FREQUENCIES:
            self._direct = frozenset(distinct.tolist())
            self.info = {'method': 'adaptive', 'tolerance': options['tolerance'], 'converged': True, 'basis_size': 0,
                         'factorizations': 0, 'expansion_frequencies': [], 'n_frequencies': int(omegas.size),
                         'max_residual': 0.0, 'worst_frequency': float(distinct[0]) / (2.0 * math.pi),
                         'verified_error': math.nan, 'seconds': 0.0,
                         'direct_frequencies': (distinct / (2.0 * math.pi)).tolist(),
                         'warnings': [f'a reduced model does not pay for fewer than {MIN_FREQUENCIES} different '
                                      f'frequencies ({distinct.size} here): each is solved directly']}
            return self.info
        centre = float(distinct[distinct.size // 2])
        with self.cell.frozen(distinct[-1]) if self.cell is not None else _nothing():
            self.check_split(0.5 * (distinct[0] + distinct[1]))
            self.scale = self.pencil.diagonal_scale(centre)
            faces = self.pencil.faces
            rows = np.concatenate([face.rows for face in faces]) if faces else np.zeros(0, dtype=np.int64)
            self._face_scale = [self.scale[face.rows][:, None] for face in faces]
            model = BorderedHarmonicModel(self.pencil.reduced_terms(self._phases, self.scale), rows, self._state,
                                          self._factorize, self.part_rows, self.label)
            self.info = model.train(omegas, tolerance=options['tolerance'], moments=options['moments'],
                                    max_points=options['max_points'])
            kept = np.setdiff1d(distinct, model.direct_omegas)
            if kept.size:
                self._coordinates = dict(zip(kept.tolist(), model.reduced_coordinates(kept)))
        self._direct = frozenset(model.direct_omegas.tolist())
        self._basis = np.array(model.basis)   # the model with its terms and sketches goes
        return self.info

    def solution(self, omega):
        """The free unknowns at a planned frequency, None where it is left to a direct solve; RuntimeError elsewhere."""
        omega = float(omega)
        if omega in self._direct:
            return None
        if omega not in self._coordinates:
            raise RuntimeError(f'{self.label}: {omega / (2.0 * math.pi):.9g} Hz is not among the planned frequencies')
        reduced = self.scale * (self._basis @ self._coordinates[omega])
        return self.pencil.spread(reduced, self._phases(omega))

    def check_split(self, omega) -> None:
        """ValueError where the split pencil times a random vector is not P^H A P times it with the matrices as they are
        assembled: a part that depends on the frequency in another way."""
        generator = np.random.default_rng(_PROBE_SEED)
        probe = generator.normal(size=self.pencil.n_rows) / np.sqrt(np.abs(self.pencil.values(
            omega, self._phases(omega))[self.pencil._diagonal]) + 1e-300)
        import scipy.sparse
        phases = self._phases(omega)
        split = scipy.sparse.csr_matrix((self.pencil.values(omega, phases), self.pencil.indices, self.pencil.indptr),
                                        shape=(self.pencil.n_rows,) * 2) @ probe
        assembled = self.pencil.gather(self.assembled_product(omega, self.pencil.spread(probe, phases)), phases)
        scale = self.pencil.diagonal_scale(omega)
        difference = float(np.linalg.norm(scale * (split - assembled)))
        if not difference <= SPLIT_RTOL * float(np.linalg.norm(scale * assembled)):
            raise ValueError(f'{self.label}: the matrix is not the sum of fixed matrices times functions of the '
                             f"frequency the reduced model assumes (relative difference {difference:.3g}): use "
                             "sweep_method 'direct'")

    def _factorize(self, omega):
        return _ScaledFactor(self.factor_of(omega), self.scale)

    def _state(self, omega):
        """fem.reduced_bordered.FrequencyState in the scaled unknowns."""
        import scipy.linalg
        from ...fem.reduced_bordered import FrequencyState
        phases = self._phases(omega)
        load = self.scale * self.pencil.gather(self.rhs_of(omega), phases)
        if not self.pencil.faces:
            return FrequencyState(np.zeros((0, 0), dtype=np.complex128), np.zeros(0, dtype=np.complex128), load)
        cell = self.cell.at(omega)
        waves = self.pencil.waves(cell['blocks'], phases)
        vectors = scipy.linalg.block_diag(*(scale * own for scale, (own, _) in zip(self._face_scale, waves)))
        strengths = self.border_scale * np.concatenate([1.0 / compliance for _, compliance in waves])
        ports, first, pressure = [], 0, self.pressure_of(omega)
        for port, (own, _) in zip(self.cell.ports, waves):
            weights, arriving = port.observed()
            ports.append((slice(first, first + own.shape[1]), pressure * weights, arriving,
                          float(np.linalg.norm(arriving))))
            first += own.shape[1]
        return FrequencyState(vectors.astype(np.complex128), strengths, load, ports)


@contextmanager
def _nothing():
    yield


class _ScaledFactor:
    """Factor of A (with h border rows) as the solve of R A R x = b on the unknowns alone."""

    def __init__(self, factor, scale):
        self.factor, self.scale = factor, scale

    def solve_host(self, rhs) -> np.ndarray:
        factor, n_waves = self.factor
        full = np.concatenate([rhs / self.scale, np.zeros(n_waves, dtype=np.complex128)])
        return np.asarray(factor.solve_host(full), dtype=np.complex128)[:self.scale.size] / self.scale


class CellTerms:
    """Ties and ports of one acoustic system: the Bloch wave vector of a frequency (the incident port's angles, else the
    fixed bloch_k), the phases of the ties, the waves and the load of the ports."""

    def __init__(self, system, ties=None, ports=(), bloch_k=(0.0, 0.0, 0.0)):
        self.system, self.ties, self.ports, self.bloch_k = system, ties, tuple(ports), tuple(bloch_k)
        self.omega_max = 0.0           # [rad/s] the highest frequency planned or solved
        self._state = self._columns = None
        self._frozen = False

    def wave_vector(self, omega) -> tuple:
        """(k_x, k_y, k_z) [rad/m] of the cell at omega [rad/s] (0 along axes that are not periodic)."""
        for port in self.ports:
            chosen = port.incident_wave_vector(omega)
            if chosen is not None:
                return chosen
        return self.bloch_k

    def phases(self, omega):
        """TiePhases at omega, None without periodic faces."""
        return None if self.ties is None else self.ties.phases(self.wave_vector(omega))

    def columns(self) -> tuple:
        """(columns, row_of) of the ties over the system's free dofs (PeriodicTies.columns), (None, None) without."""
        if self.ties is None:
            return None, None
        pencil = self.system.pencil
        if self._columns is None or self._columns[0] is not pencil:
            free = np.zeros(pencil.shape[0], dtype=bool)
            free[pencil.free] = True
            self._columns = (pencil, self.ties.columns(free))
        return self._columns[1]

    def port_unknowns(self) -> list:
        """The free unknowns (positions in pencil.free) of every port's face."""
        return [np.searchsorted(self.system.pencil.free, port.rows) for port in self.ports]

    @contextmanager
    def frozen(self, omega_max):
        """Keep the orders listed for omega_max [rad/s], at the frequencies above it too."""
        self.omega_max = max(self.omega_max, float(omega_max))
        self._state = None
        self.at(self.omega_max)
        self._frozen, self._state = True, None
        try:
            yield
        finally:
            self._frozen, self._state = False, None

    def at(self, omega) -> dict:
        """{'phases' (TiePhases or None), 'blocks' (PortBlock per port), 'waves' (the same, real ones where the joined
        matrix can stay symmetric), 'load' (system numbering) or None} at omega, kept for the last one."""
        omega = float(omega)
        if self._state is not None and self._state[0] == omega and self._state[1] is self.system.pencil:
            return self._state[2]
        pencil = self.system.pencil
        wave_vector, phases = self.wave_vector(omega), self.phases(omega)
        if self.ties is not None:
            self.ties.check_held(pencil.fixed, self.system.fixed_value, phases, self.system.label())
        blocks, waves, load = [], [], None
        if self.ports:
            if not self._frozen:
                self.omega_max = max(self.omega_max, omega)
                top = self.omega_max, self.wave_vector(self.omega_max)
                for port in self.ports:
                    port.select(omega, wave_vector, top)
            waves = blocks = [port.prepare(omega, wave_vector) for port in self.ports]
            for port in self.ports:
                own = port.load()
                if own is not None:
                    load = own if load is None else load + own
            if phases is None or phases.real:   # else the matrix is general anyway
                real = [real_waves(block) for block in blocks]
                waves = blocks if any(block is None for block in real) else real
        state = {'phases': phases, 'blocks': blocks, 'waves': waves, 'load': load}
        self._state = (omega, pencil, state)
        return state


class JoinedSystem:
    """Mixin before a fem.harmonic system: with cell_terms (CellTerms) set, its frequencies are solved on the joined
    matrix or from the reduced model of plan_joined (module header); without them nothing changes."""
    cell_terms = None
    _joined = None           # (pencil, loss terms, JoinedPencil) of the assembled system
    _joined_waves = 0        # border rows of the last factor
    _joined_rows = None      # the row count whose elimination order was told to the runtime
    _sweep = None            # (pencil, JoinedSweep) of plan_joined

    def joined_pencil(self) -> JoinedPencil:
        """The JoinedPencil of K, C, M and the loss terms, kept with them."""
        pencil, losses = self.pencil, self.loss_terms
        if self._joined is None or self._joined[0] is not pencil or self._joined[1] is not losses:
            cell = self.cell_terms
            row_of = cell.columns()[1]
            ties = None if row_of is None else (row_of, cell.ties.steps[pencil.free], int(row_of.max()) + 1)
            self._joined = (pencil, losses, JoinedPencil(
                [(matrix, coefficient, 0, 0) for matrix, coefficient in self.free_parts()], pencil.free.size, ties,
                cell.port_unknowns(), self.symmetric))
        return self._joined[2]

    def free_parts(self) -> list:
        """[(CSR on the free dofs, coefficient(omega))] of A(omega): K, j omega C, -omega^2 M and the loss terms."""
        pencil = self.pencil
        parts = [(pencil.part('stiffness'), PowerCoefficient(1.0, 0)), (pencil.part('mass'), PowerCoefficient(-1.0, 2))]
        if pencil.has_damping:
            parts.append((pencil.part('damping'), PowerCoefficient(1j, 1)))
        if self.loss_terms is not None:
            parts += [(matrix[pencil.free][:, pencil.free].tocsr(), coefficient)
                      for matrix, coefficient in self.loss_terms.system_terms()]
        return parts

    def free_rhs(self, omega) -> np.ndarray:
        """Load minus the lift of the held values on the free dofs (the loss terms' lift included)."""
        pencil = self.pencil
        rhs = np.array(self.load_vector()[pencil.free], dtype=np.complex128)
        if pencil.fixed.size and np.any(self.fixed_value != 0.0):
            rhs -= pencil.coupling(omega) @ self.fixed_value
            if self.loss_terms is not None:
                rhs -= self.loss_terms.system_matrix(omega)[pencil.free][:, pencil.fixed] @ self.fixed_value
        return rhs

    def plan_joined(self, omegas, options, prepare) -> dict:
        """One reduced model of the sweep over omegas [rad/s] (JoinedSweep); prepare(omega) sets the loads of a
        frequency. Returns its info; solve() then reads it until the operator changes."""
        self._sweep = None
        self.ensure_assembled()
        pencil = self.joined_pencil()

        def rhs_of(omega):
            prepare(omega)
            return self.free_rhs(omega)

        def factor_of(omega):
            self._factorize(omega)
            return _Checked(self, omega), self._joined_waves
        sweep = JoinedSweep(pencil, self.cell_terms, rhs_of, factor_of,
                            lambda omega, vector: self.pencil.reduced(omega) @ vector, (slice(0, pencil.n_rows),),
                            self.label())
        try:
            info = sweep.plan(omegas, options)
        except Exception:
            self._drop_factor()
            raise
        if not info['direct_frequencies']:
            self._drop_factor()
        self._sweep = (self.pencil, sweep)
        return info

    def _drop_factor(self) -> None:
        from ...solvers.cudss_factor import release_factor
        factor, self._factor = self._factor, None
        release_factor(factor)

    def clear_reduced(self) -> None:
        super().clear_reduced()
        self._sweep = None

    def solve(self, omega, fields=True) -> np.ndarray:
        if self._sweep is None:
            return super().solve(omega, fields)
        planned, sweep = self._sweep
        if self.operator_dirty or self.pencil is not planned:
            raise RuntimeError(f'{self.label()}: the operator changed after the reduced sweep was planned')
        omega = float(omega)
        free = sweep.solution(omega)
        if free is None:
            return super().solve(omega, fields)
        solution = np.zeros(planned.shape[0], dtype=np.complex128)
        solution[planned.fixed], solution[planned.free] = self.fixed_value, free
        self._store_solution(solution)
        self.last_omega = omega
        self.n_solves += 1
        return self.values

    def _factorize(self, omega, extra=None) -> None:
        """extra (the loss terms of the frequency) is among the joined pencil's own parts."""
        if self.cell_terms is None:
            super()._factorize(omega, extra)
            return
        from ...solvers.cudss_factor import CudssAccuracyError
        from ...solvers.host_direct import HostDirectAccuracyError
        state, pencil = self.cell_terms.at(omega), self.joined_pencil()
        waves = pencil.waves(state['waves'], state['phases'])
        matrix, symmetric, scale = pencil.matrix(omega, state['phases'], waves)
        self._joined_waves = matrix.shape[0] - pencil.n_rows
        self._expect_joined(matrix.shape[0])
        try:
            self._factor = self.linear_solver.factorize_host(matrix, symmetric=symmetric, row_scale=scale,
                                                             scale_superlu=True, previous=self._factor)
        except (CudssAccuracyError, HostDirectAccuracyError) as exc:
            raise self._accuracy_error(exc, omega) from None
        except RuntimeError as exc:
            raise ValueError(f'{self.label()}: the harmonic operator is singular at f = {omega / (2.0 * math.pi):.6g} '
                             f'Hz ({exc}): a lossless resonance on the drive frequency') from None

    def _expect_joined(self, n_rows) -> None:
        """The counted elimination order of the joined matrix (tied dofs as one, the border last)."""
        key = (self.pencil, n_rows)
        if self._joined_rows is not None and self._joined_rows[0] is key[0] and self._joined_rows[1] == n_rows:
            return
        self._joined_rows = key
        rows = np.full(self.full.n_dofs, -1, dtype=np.int64)
        rows[self.global_ids] = tied_rows(self.pencil.shape[0], self.pencil.free, self.cell_terms.columns()[0],
                                          None if self.cell_terms.ties is None else self.cell_terms.ties.master)
        expect_order(self.linear_solver, self.full, rows, n_rows=n_rows, elements=self.active_elements(),
                     element=self.dissection_element)

    def _solve_free(self, rhs, omega, extra) -> tuple:
        if self.cell_terms is None:
            return super()._solve_free(rhs, omega, extra)
        pencil, phases = self.joined_pencil(), self.cell_terms.phases(omega)
        load = pencil.gather(np.asarray(rhs, dtype=np.complex128), phases)
        solution = self.solve_joined(np.concatenate([load, np.zeros(self._joined_waves, dtype=np.complex128)]), omega)
        return pencil.spread(solution[:pencil.n_rows], phases), None

    def solve_joined(self, load, omega) -> np.ndarray:
        """The joined unknowns, border included, on the current factor (a missed accuracy check: fem.harmonic)."""
        return super()._solve_free(load, omega, None)[0]

    def solve_loads(self, loads):
        if self.cell_terms is not None:
            raise RuntimeError(f'{self.label()}: further loads are not solved with periodic faces or sound ports')
        return super().solve_loads(loads)


class _Checked:
    """solve_host of a JoinedSystem's current factor."""

    def __init__(self, system, omega):
        self.system, self.omega = system, omega

    def solve_host(self, rhs) -> np.ndarray:
        return self.system.solve_joined(rhs, self.omega)


def tied_rows(n_dofs, free, columns=None, master=None) -> np.ndarray:
    """(n_dofs,) row of the reduced matrix each dof belongs to (-1 none): its place among the free dofs, or that of its
    master among the tie columns."""
    rows = np.full(n_dofs, -1, dtype=np.int64)
    if columns is None:
        rows[free] = np.arange(len(free))
        return rows
    rows[columns] = np.arange(len(columns))
    return rows[master]
