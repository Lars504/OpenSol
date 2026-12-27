"""The monolithic fluid-solid matrix of structure_coupling as a pencil sum_k c_k(omega) X_k on one fixed pattern
(CoupledPencil), factorised by SparseDirectSolver.factorize_pencil: on the device with cuDSS, on the kept analysis with
MUMPS / PARDISO; and the |diag|^-1/2 equilibration of both routes of the coupling. Host numpy, scipy in functions."""
# Matrix (structure_coupling header; w = 2 pi axisymmetric, 1 else): [[A_s, w S], [w S^T, (w / omega^2) A_f]] with
#   A_s = K_s + j L_s - omega^2 M_s + sum_g c_g(omega) X_g   (solid; X_g: the viscoelastic modulus groups)
#   A_f = K_f + j omega C_f - omega^2 M_f + E_f(omega)       (fluid; E_f: the thermoviscous / attenuation loss block)
# so, on the union pattern of the four blocks,
#   constant: K_s + j L_s, w S, w S^T, -w M_f (omega^2 cancels)      -omega^2: M_s
#   w / omega^2: K_f                                                 j w / omega: C_f (only when it is not 0)
# PML layers (elastic and acoustic) stretch at one reference frequency, so they sit in the fixed K and M (complex), and
# impedance / radiation conditions in C_f. What has no fixed coefficient of its own (the solid terms c_g X_g, whose
# values are fixed, and w / omega^2 E_f, whose values are read each frequency) goes in as factorize_pencil's `extra` at
# slots mapped once: one union slot set of all of them. The term values stay float64 without losses, PML or impedance,
# so a lossless model factors real. The pattern arrays are never modified (factors match them by identity).
from typing import NamedTuple

import numpy as np

from ...fem.assembly import pattern_sum
from ...solvers.cudss_factor import SYMMETRY_TOLERANCE, csr_rows, relative_asymmetry

CONSTANT, MASS, TERM = 'constant', 'mass', 'term'   # SolidPart.role: a fixed factor, -omega^2, or c(omega)


class SolidPart(NamedTuple):
    """One part c(omega) X of the solid pencil and its free / held blocks (host CSR)."""
    role: str                # CONSTANT, MASS (coefficient -omega^2) or TERM (any c(omega))
    coefficient: object      # c(omega) (CONSTANT: the same number at every omega)
    free_free: object
    free_held: object
    full: object


def equilibration_scale(diagonal, label) -> np.ndarray:
    """R = |diag|^-1/2 of the matrix diagonal, a zero entry taken as the smallest positive one (equilibration only: a
    zero pivot is the factor's business); ValueError when no entry is positive."""
    diagonal = np.abs(diagonal)
    positive = diagonal > 0.0
    if not positive.any():
        raise ValueError(f'{label}: the monolithic system has a zero diagonal')
    diagonal[~positive] = diagonal[positive].min()
    return 1.0 / np.sqrt(diagonal)


def _canonical(matrix):
    """The CSR with sorted, summed entries (a copy only when it is not canonical)."""
    matrix = matrix.tocsr()
    if not matrix.has_canonical_format:
        matrix = matrix.copy()
        matrix.sum_duplicates()
    return matrix


def _positions(pattern, matrix) -> np.ndarray:
    """Int64 position in the canonical CSR `pattern` of every entry of the canonical CSR `matrix` (same shape);
    RuntimeError when one is not there."""
    if matrix.nnz == pattern.nnz and np.array_equal(matrix.indptr, pattern.indptr) and np.array_equal(
            matrix.indices, pattern.indices):
        return np.arange(pattern.nnz, dtype=np.int64)
    keys = csr_rows(pattern.indptr) * pattern.shape[1] + pattern.indices   # ascending: a canonical pattern
    wanted = csr_rows(matrix.indptr) * matrix.shape[1] + matrix.indices
    if not wanted.size:
        return np.zeros(0, dtype=np.int64)
    where = np.minimum(np.searchsorted(keys, wanted), max(keys.size - 1, 0))
    if not keys.size or not np.array_equal(keys[where], wanted):
        raise RuntimeError('a term of the coupled fluid-solid matrix has entries outside its block pattern')
    return where.astype(np.int64)


class CoupledPencil:
    """The coupled matrix (module header) of solid parts (SolidPart), the interface block coupling = w S (free solid x
    free fluid CSR), a fem.harmonic.HarmonicPencil of the fluid, ring = w, and fluid_loss = the fluid's frequency_terms
    matrix at some omega (system numbering, one pattern at every omega) or None. Valid while those stay; attach(runtime)
    once, then factorize per frequency."""

    def __init__(self, solid_parts, coupling, fluid, ring, fluid_loss=None, label='structure coupling'):
        from scipy.sparse import csr_matrix
        self.label = str(label)
        self.ring = float(ring)
        self.pencil = None            # sparse_direct.DevicePencil / HostPencil of attach
        self._slots = None            # stored-layout positions of the extra entries (attach)
        self._loss_pattern = None
        blocks = [_canonical(part.free_free) for part in solid_parts]
        coupling = _canonical(coupling)
        transposed = _canonical(coupling.T)
        solid = pattern_sum(blocks)
        fluid_indices, fluid_indptr, fluid_take = fluid.free_pattern
        n_solid, n_fluid = coupling.shape
        if solid.shape[0] != n_solid or fluid.free.size != n_fluid:
            raise ValueError(f'{self.label}: interface block {coupling.shape} between {solid.shape[0]} solid'
                             f' and {fluid.free.size} fluid unknowns')
        fluid_pattern = csr_matrix((np.zeros(fluid_indices.size), fluid_indices, fluid_indptr),
                                   shape=(n_fluid, n_fluid))
        # the union pattern row by row: solid | coupling, then transposed coupling | fluid (both canonical, the column
        # ranges ordered), so an entry's position is its own plus the other block's entries of the rows up to it
        self.n_rows = n_solid + n_fluid
        base = int(solid.nnz + coupling.nnz)
        self.nnz = base + int(transposed.nnz + fluid_pattern.nnz)
        index_dtype = np.int32 if max(self.n_rows, self.nnz) < 2 ** 31 else np.int64
        indptr = np.concatenate([solid.indptr.astype(np.int64) + coupling.indptr,
                                 base + (transposed.indptr.astype(np.int64) + fluid_pattern.indptr)[1:]])
        at_solid = np.arange(solid.nnz) + np.repeat(coupling.indptr[:-1], np.diff(solid.indptr))
        at_coupling = np.arange(coupling.nnz) + np.repeat(solid.indptr[1:], np.diff(coupling.indptr))
        at_transposed = base + np.arange(transposed.nnz) + np.repeat(fluid_pattern.indptr[:-1],
                                                                     np.diff(transposed.indptr))
        at_fluid = base + np.arange(fluid_pattern.nnz) + np.repeat(transposed.indptr[1:],
                                                                   np.diff(fluid_pattern.indptr))
        indices = np.empty(self.nnz, dtype=index_dtype)
        indices[at_solid] = solid.indices
        indices[at_coupling] = coupling.indices + n_solid
        indices[at_transposed] = transposed.indices
        indices[at_fluid] = fluid_pattern.indices + n_solid
        self.indptr, self.indices = indptr.astype(index_dtype), indices

        # ---- the terms of fixed coefficient form ----
        stiffness, damping, mass = (data[fluid_take] for data in (fluid.stiffness_data, fluid.damping_data,
                                                                  fluid.mass_data))
        fixed = [(complex(part.coefficient(1.0)), block) for part, block in zip(solid_parts, blocks)
                 if part.role == CONSTANT]
        solid_mass = [block for part, block in zip(solid_parts, blocks) if part.role == MASS]
        is_complex = np.iscomplexobj(mass) or any(factor.imag != 0.0 or np.iscomplexobj(block.data)
                                                  for factor, block in fixed)
        constant = np.zeros(self.nnz, dtype=np.complex128 if is_complex else np.float64)
        for factor, block in fixed:
            constant[at_solid[_positions(solid, block)]] += (factor if is_complex else factor.real) * block.data
        constant[at_coupling] = coupling.data
        constant[at_transposed] = transposed.data
        constant[at_fluid] = -self.ring * mass
        solid_term = np.zeros(self.nnz, dtype=np.result_type(np.float64, *(block.dtype for block in solid_mass)))
        for block in solid_mass:
            solid_term[at_solid[_positions(solid, block)]] += block.data
        self.terms = [constant, solid_term, self._on_union(at_fluid, stiffness)]
        self._has_damping = bool(np.any(damping != 0))
        if self._has_damping:
            self.terms.append(self._on_union(at_fluid, damping))

        # ---- the frequency-dependent rest (extra) ----
        rows = csr_rows(self.indptr)
        diagonal = np.flatnonzero(self.indices == rows)
        self._diagonal_rows = rows[diagonal]
        self._diagonals = [term[diagonal] for term in self.terms]
        self._solid_terms, parts = [], []   # (c(omega), values), int64 union positions of each extra part
        for part, block in zip(solid_parts, blocks):
            if part.role == TERM:
                self._solid_terms.append((part.coefficient, block.data))
                parts.append(at_solid[_positions(solid, block)])
        self._extra_blocks = [block for part, block in zip(solid_parts, blocks) if part.role == TERM]
        if fluid_loss is not None:
            block, self._loss_take = self._free_loss_block(fluid_loss, fluid)
            parts.append(at_fluid[_positions(fluid_pattern, block)])
            self._extra_blocks.append(block)
        self._extra_positions = np.unique(np.concatenate(parts)) if parts else None   # int64, into the union pattern
        self._extra_index = [np.searchsorted(self._extra_positions, positions) for positions in parts]
        if parts:
            self._extra_rows, self._extra_columns = rows[self._extra_positions], self.indices[self._extra_positions]

    def _on_union(self, positions, values) -> np.ndarray:
        term = np.zeros(self.nnz, dtype=np.result_type(values.dtype, np.float64))
        term[positions] = values
        return term

    def _free_loss_block(self, fluid_loss, fluid) -> tuple:
        """(free x free canonical CSR of the fluid's loss matrix, int64 positions of its entries in that matrix's data),
        the matrix's pattern kept for loss_values."""
        from scipy.sparse import csr_matrix
        matrix = fluid_loss.tocsr()
        if not matrix.has_canonical_format:
            raise RuntimeError(f'{self.label}: the frequency-dependent fluid matrix is not a canonical CSR')
        self._loss_pattern = (matrix.indptr, matrix.indices)
        position = np.full(matrix.shape[0], -1, dtype=np.int64)   # system dof -> free position, -1 held
        position[fluid.free] = np.arange(fluid.free.size)
        rows, columns = position[csr_rows(matrix.indptr)], position[matrix.indices]
        take = np.flatnonzero((rows >= 0) & (columns >= 0))
        indptr = np.concatenate([[0], np.cumsum(np.bincount(rows[take], minlength=fluid.free.size))])
        return csr_matrix((matrix.data[take], columns[take], indptr), shape=(fluid.free.size,) * 2), take

    @property
    def has_fluid_loss(self) -> bool:
        return self._loss_pattern is not None

    # ---- the matrix at one frequency ----
    def coefficients(self, omega) -> list:
        """c_k of the terms at omega [rad/s] (complex only for the damping term)."""
        square = omega * omega
        values = [1.0, -square, self.ring / square]
        return values + [1j * (self.ring / omega)] if self._has_damping else values

    def extra_values(self, omega, fluid_loss=None):
        """Complex128 values of the frequency-dependent rest at omega [rad/s] on its entry set (None without one);
        fluid_loss: the fluid's frequency_terms matrix of this omega (required exactly when one was given at the
        start). RuntimeError when its pattern changed."""
        if (fluid_loss is not None) != self.has_fluid_loss:
            built = 'with' if self.has_fluid_loss else 'without'
            raise RuntimeError(f'{self.label}: the coupled pencil was built {built}'
                               ' a frequency-dependent fluid matrix')
        if self._extra_positions is None:
            return None
        extra = np.zeros(self._extra_positions.size, dtype=np.complex128)
        for (coefficient, values), index in zip(self._solid_terms, self._extra_index):
            extra[index] += complex(coefficient(omega)) * values   # unique within a term: a fancy += sums it once
        if fluid_loss is not None:
            matrix = fluid_loss.tocsr()
            for new, old in zip((matrix.indptr, matrix.indices), self._loss_pattern):
                if new is not old and not np.array_equal(new, old):
                    raise RuntimeError(f'{self.label}: the pattern of the frequency-dependent fluid matrix changed')
            extra[self._extra_index[-1]] += (self.ring / (omega * omega)) * matrix.data[self._loss_take]
        return extra

    def row_scale(self, coefficients, extra) -> np.ndarray:
        """Float64 (n_rows,) equilibration_scale of the combined matrix from the terms' diagonals."""
        stored = sum(coefficient * diagonal for coefficient, diagonal in zip(coefficients, self._diagonals))
        diagonal = np.zeros(self.n_rows, dtype=np.complex128)
        diagonal[self._diagonal_rows] = stored
        if extra is not None:
            on_diagonal = self._extra_rows == self._extra_columns
            diagonal[self._extra_rows[on_diagonal]] += extra[on_diagonal]
        return equilibration_scale(diagonal, self.label)

    def matrix(self, omega, fluid_loss=None):
        """Host complex CSR of the matrix at omega [rad/s] (self-tests; before attach drops the host terms)."""
        from scipy.sparse import csr_matrix
        if self.terms is None:
            raise RuntimeError(f'{self.label}: the host terms of the coupled pencil are on the device')
        values = np.zeros(self.nnz, dtype=np.complex128)
        for coefficient, term in zip(self.coefficients(omega), self.terms):
            values += coefficient * term
        extra = self.extra_values(omega, fluid_loss)
        if extra is not None:
            values[self._extra_positions] += extra
        return csr_matrix((values, self.indices, self.indptr), shape=(self.n_rows, self.n_rows))

    # ---- the factor ----
    def attach(self, runtime) -> None:
        """Hand the terms to the direct solver runtime (sparse_direct.SparseDirectSolver on a cuDSS / MUMPS / PARDISO
        back end; symmetric when every term and extra block is, checked once); map the extra entries to its layout."""
        symmetric = all(relative_asymmetry(block) <= SYMMETRY_TOLERANCE for block in self._extra_blocks)
        self.pencil = runtime.pencil(self.indptr, self.indices, self.terms, symmetric=symmetric)
        if self.pencil is None:
            raise RuntimeError(f"{self.label}: the back end '{runtime.back_end}' takes no pencil")
        self.terms = self._extra_blocks = None   # a HostPencil keeps the arrays, a DevicePencil its device copies
        if self._extra_positions is None:
            return
        if self.pencil.lower_stored:   # the lower triangle only: the entry set shrinks before its slots are looked up
            self._kept = np.flatnonzero(self._extra_columns <= self._extra_rows)
        else:
            self._kept = slice(None)
        self._slots = self.pencil.slots(self._extra_rows[self._kept], self._extra_columns[self._kept])
        if self._slots is None:
            raise RuntimeError(f'{self.label}: a frequency-dependent entry is not in the coupled pattern')

    def factorize(self, runtime, omega, previous=None, fluid_loss=None):
        """The runtime's factor of the equilibrated matrix at omega [rad/s] (previous: the last one, refreshed on its
        plan / analysis; its accuracy check is the first solve: CudssAccuracyError / HostDirectAccuracyError there)."""
        coefficients = self.coefficients(omega)
        extra = self.extra_values(omega, fluid_loss)
        scale = self.row_scale(coefficients, extra)
        return runtime.factorize_pencil(self.pencil, coefficients, row_scale=scale, previous=previous,
                                        extra=None if extra is None else (self._slots, extra[self._kept]),
                                        scale_superlu=True)
