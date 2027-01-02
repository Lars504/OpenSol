"""Joined solves of the frequency-domain pressure acoustics: the periodic (Bloch) ties of a unit cell and the bordered
rows of the sound ports put onto the matrix of a frequency, of the fluid alone (JoinedSystem, mixed into the acoustic
fem.harmonic systems) or of fluid and solid (structure_coupling). Host numpy, scipy inside functions."""
# A = the matrix on the free unknowns. Ties x = P x_r (fem.dofs: a dof on a hi side is its partner times e^{-j k L}),
# the test functions carry the conjugate phase: A_r = P^H A P. Ports add sum_h D_h u_h u_h^H (sound_ports header)
# through one border unknown per port wave instead of a dense block on the face:
#   [[P^H A P, P^H U], [(P^H U)^H, -E]] [x_r; y] = [P^H f; 0],   E = 1 / D,   y = E^-1 U^H x.
# A is complex symmetric, so the joined matrix is when P and U are real: always without a Bloch phase (the waves of a
# duct are real), and on a cell whose phases are +-1, where the waves of orders k_t and -k_t decay alike and are taken
# as their real sum and difference (real_waves). Any other phase needs a general LU: twice the entries of an LDL^T on
# MUMPS, PARDISO and cuDSS; host SuperLU is a general LU in both cases. Every pattern stays the same over a sweep while
# the number of port waves does, so orders and analyses are reused.
import math
from copy import copy
from dataclasses import dataclass, replace

import numpy as np

from ...fem.assembly import pattern_sum
from ...fem.dissection import expect_order
from ...fem.dofs import bloch_prolongation

REAL_PHASE_SLACK = 1e-12       # rad: k L this close to a multiple of pi is one (the matrix then stays symmetric)
REAL_WAVE_RTOL = 1e-10         # imaginary part of a combined port wave, x its largest entry, that counts as 0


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

    def angles(self, wave_vector) -> tuple:
        """(k L [rad], bool: a multiple of pi within REAL_PHASE_SLACK, the multiple) per periodic axis of a Bloch wave
        vector [rad/m]."""
        angles = np.array([float(wave_vector[axis]) * self.extents[axis] for axis in self.axes])
        whole = np.rint(angles / math.pi)
        near = np.abs(angles - whole * math.pi) <= REAL_PHASE_SLACK * np.maximum(1.0, np.abs(angles))
        return angles, near, whole

    def prolongation(self, wave_vector, free):
        """(columns, CSR P over the free dofs, phase per dof) at a Bloch wave vector (fem.dofs.bloch_prolongation; real
        when every phase is)."""
        angles, near, whole = self.angles(wave_vector)
        if near.all():
            phase = np.where((self.steps @ whole.astype(np.int64)) % 2, -1.0, 1.0)
        else:
            phase = np.exp(-1j * (self.steps @ angles))
        columns, prolongation = bloch_prolongation(self.master, phase, free)
        return columns, prolongation[np.flatnonzero(free)], phase

    def check_held(self, fixed, values, phase, label) -> None:
        """ValueError where the values (complex) held at the dofs `fixed` do not carry the phase of their ties, or a
        value other than 0 is held on one side alone."""
        held = np.zeros(self.master.size, dtype=np.complex128)
        held[fixed] = values
        if not np.any(held):
            return
        group = np.zeros(self.master.size, dtype=bool)         # masters of a group with a held dof
        group[self.master[fixed]] = True
        tied = np.flatnonzero(group[self.master])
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


def border(blocks, n_system) -> tuple:
    """(CSR (n_system, h) of the waves of every port side by side, compliance (h,))."""
    import scipy.sparse
    parts = [scipy.sparse.csr_matrix((block.vectors.ravel(),
                                      (np.repeat(block.rows, block.vectors.shape[1]),
                                       np.tile(np.arange(block.vectors.shape[1]), block.rows.size))),
                                     shape=(n_system, block.vectors.shape[1])) for block in blocks]
    return scipy.sparse.hstack(parts, format='csr'), np.concatenate([block.compliance for block in blocks])


def _tied(matrix, prolongation, columns=True):
    """CSR P^H M P (columns False: P^H M) of a prolongation with one entry per row (none: tied to a dof held at 0, left
    out): every stored entry moved to its master's row (and column). scipy's sparse product drops entries that cancel,
    so the pattern, and with it the kept order and analysis, would change over a sweep."""
    import scipy.sparse
    entries = matrix.tocoo()
    row, col, values = entries.row, entries.col, entries.data
    master, phase = prolongation.indices, prolongation.data
    if phase.size < prolongation.shape[0]:
        kept = np.diff(prolongation.indptr) > 0
        master, phase = np.zeros(kept.size, dtype=master.dtype), np.zeros(kept.size, dtype=phase.dtype)
        master[kept], phase[kept] = prolongation.indices, prolongation.data
        stays = kept[row] & kept[col] if columns else kept[row]
        row, col, values = row[stays], col[stays], values[stays]
    shape = (prolongation.shape[1], prolongation.shape[1] if columns else matrix.shape[1])
    complex_phase = np.iscomplexobj(phase)
    values = values * (np.conj(phase[row]) if complex_phase else phase[row])
    if columns:
        values, col = values * phase[col], master[col]
    return scipy.sparse.coo_matrix((values, (master[row], col)), shape=shape).tocsr()


def joined_matrix(matrix, prolongation=None, waves=None, symmetric=True) -> tuple:
    """(CSR of the joined matrix, its symmetry, row scale |diagonal|^-1/2) of a square CSR `matrix` on the free
    unknowns (module header); waves = (CSR vectors (n_free, h), compliance E (h,)) of the ports or None."""
    import scipy.sparse
    if prolongation is not None:
        matrix = _tied(matrix, prolongation)
        symmetric = symmetric and not np.iscomplexobj(prolongation.data)
    if waves is not None:
        vectors, compliance = waves
        if prolongation is not None:
            vectors = _tied(vectors, prolongation, columns=False)
        symmetric = symmetric and not np.iscomplexobj(vectors.data)
        matrix = scipy.sparse.bmat([[matrix, vectors], [vectors.conj().T, scipy.sparse.diags(-np.asarray(compliance))]],
                                   format='csr')
    matrix.sum_duplicates()
    diagonal = np.abs(matrix.diagonal())
    positive = diagonal > 0.0
    if not positive.any():
        raise ValueError('the joined system has a zero diagonal')
    diagonal[~positive] = diagonal[positive].min()   # equilibration only (a zero pivot is the factor's business)
    return matrix, symmetric, 1.0 / np.sqrt(diagonal)


def joined_load(rhs, prolongation=None, n_waves=0) -> np.ndarray:
    """P^H rhs with a zero per border row."""
    rhs = np.asarray(rhs, dtype=np.complex128)
    reduced = rhs if prolongation is None else prolongation.conj().T @ rhs
    return np.concatenate([reduced, np.zeros(n_waves, dtype=np.complex128)]) if n_waves else reduced


def spread_solution(solution, prolongation=None, n_waves=0) -> np.ndarray:
    """The free unknowns x = P x_r of a joined solution (the border unknowns dropped)."""
    reduced = solution[:solution.size - n_waves] if n_waves else solution
    return reduced if prolongation is None else prolongation @ reduced


class CellTerms:
    """Ties and ports of one acoustic system: the Bloch wave vector of a frequency (the incident port's angles, else the
    fixed bloch_k), the tie prolongation of its free dofs, the border waves and the load of the ports."""

    def __init__(self, system, ties=None, ports=(), bloch_k=(0.0, 0.0, 0.0)):
        self.system, self.ties, self.ports, self.bloch_k = system, ties, tuple(ports), tuple(bloch_k)
        self.omega_max = 0.0           # [rad/s] the highest frequency planned or solved
        self._state = None

    def wave_vector(self, omega) -> tuple:
        """(k_x, k_y, k_z) [rad/m] of the cell at omega [rad/s] (0 along axes that are not periodic)."""
        for port in self.ports:
            chosen = port.incident_wave_vector(omega)
            if chosen is not None:
                return chosen
        return self.bloch_k

    def at(self, omega) -> dict:
        """{'wave_vector', 'prolongation' (free system dofs x columns) or None, 'columns', 'waves' (CSR (n_free, h), E)
        or None, 'load' (system numbering) or None} at omega, kept for the last one."""
        omega = float(omega)
        if self._state is not None and self._state[0] == omega and self._state[1] is self.system.pencil:
            return self._state[2]
        pencil = self.system.pencil
        wave_vector = self.wave_vector(omega)
        free = np.zeros(pencil.shape[0], dtype=bool)
        free[pencil.free] = True
        columns = prolongation = None
        if self.ties is not None:
            columns, prolongation, phase = self.ties.prolongation(wave_vector, free)
            self.ties.check_held(pencil.fixed, self.system.fixed_value, phase, self.system.label())
        waves, load = None, None
        if self.ports:
            self.omega_max = max(self.omega_max, omega)
            top = self.omega_max, self.wave_vector(self.omega_max)
            blocks = [port.prepare(omega, wave_vector, top) for port in self.ports]
            for port in self.ports:
                own = port.load()
                if own is not None:
                    load = own if load is None else load + own
            if prolongation is None or not np.iscomplexobj(prolongation.data):   # else the matrix is general anyway
                real = [real_waves(block) for block in blocks]
                blocks = blocks if any(block is None for block in real) else real
            vectors, compliance = border(blocks, pencil.shape[0])
            waves = (vectors[pencil.free], compliance)
        state = {'wave_vector': wave_vector, 'prolongation': prolongation, 'columns': columns, 'waves': waves,
                 'load': load, 'n_waves': 0 if waves is None else int(waves[1].size)}
        self._state = (omega, pencil, state)
        return state


class JoinedSystem:
    """Mixin before a fem.harmonic system: with cell_terms (CellTerms) set, its frequencies are solved on the joined
    matrix (module header); without them nothing changes."""
    cell_terms = None
    _joined = None           # (prolongation or None, number of waves) of the last _factorize
    _joined_rows = None      # the row count whose elimination order was told to the runtime

    def _factorize(self, omega, extra=None) -> None:
        if self.cell_terms is None:
            super()._factorize(omega, extra)
            return
        from ...solvers.cudss_factor import CudssAccuracyError
        from ...solvers.host_direct import HostDirectAccuracyError
        state = self.cell_terms.at(omega)
        matrix = self.pencil.reduced(omega)
        if extra is not None:
            matrix = pattern_sum([matrix, extra])
        matrix, symmetric, scale = joined_matrix(matrix, state['prolongation'], state['waves'], self.symmetric)
        self._joined = (state['prolongation'], state['n_waves'])
        self._expect_joined(state, matrix.shape[0])
        try:
            self._factor = self.linear_solver.factorize_host(matrix, symmetric=symmetric, row_scale=scale,
                                                             scale_superlu=True, previous=self._factor)
        except (CudssAccuracyError, HostDirectAccuracyError) as exc:
            raise self._accuracy_error(exc, omega) from None
        except RuntimeError as exc:
            raise ValueError(f'{self.label()}: the harmonic operator is singular at f = {omega / (2.0 * math.pi):.6g} '
                             f'Hz ({exc}): a lossless resonance on the drive frequency') from None

    def _expect_joined(self, state, n_rows) -> None:
        """The counted elimination order of the joined matrix (tied dofs as one, the border last)."""
        key = (self.pencil, n_rows)
        if self._joined_rows is not None and self._joined_rows[0] is key[0] and self._joined_rows[1] == n_rows:
            return
        self._joined_rows = key
        rows = np.full(self.full.n_dofs, -1, dtype=np.int64)
        rows[self.global_ids] = tied_rows(self.pencil.shape[0], self.pencil.free, state['columns'],
                                          None if self.cell_terms.ties is None else self.cell_terms.ties.master)
        expect_order(self.linear_solver, self.full, rows, n_rows=n_rows, elements=self.active_elements(),
                     element=self.dissection_element)

    def _solve_free(self, rhs, omega, extra) -> tuple:
        if self.cell_terms is None:
            return super()._solve_free(rhs, omega, extra)
        prolongation, n_waves = self._joined
        solution, _ = super()._solve_free(joined_load(rhs, prolongation, n_waves), omega, extra)
        return spread_solution(solution, prolongation, n_waves), None

    def solve_loads(self, loads):
        if self.cell_terms is not None:
            raise RuntimeError(f'{self.label()}: further loads are not solved with periodic faces or sound ports')
        return super().solve_loads(loads)


def tied_rows(n_dofs, free, columns=None, master=None) -> np.ndarray:
    """(n_dofs,) row of the reduced matrix each dof belongs to (-1 none): its place among the free dofs, or that of its
    master among the tie columns."""
    rows = np.full(n_dofs, -1, dtype=np.int64)
    if columns is None:
        rows[free] = np.arange(len(free))
        return rows
    rows[columns] = np.arange(len(columns))
    return rows[master]
