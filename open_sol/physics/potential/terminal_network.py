"""Dense algebra of terminal networks (numpy only, real or complex): the principal pivot transform between a hybrid
matrix and the Maxwell (short-circuit) matrix, the mutual convention, the small Schur solve of the unit potentials of
non-voltage terminals, mirror-factor scaling and the result table of a terminal matrix.

Conventions (one terminal = one held region; the reference / ground is not a terminal):
- Maxwell matrix C: q = C v (q the flux out of each terminal: charge [C] in electrostatics, current [A] in electric
  currents, complex current in AC; v the terminal potentials). C_ii > 0, C_ij <= 0 for a passive network.
- Hybrid matrix H of a flip mask: the flagged terminals swap roles, H maps (v_kept, q_flipped) to (q_kept, v_flipped)
  in place (each entry keeps its terminal's index). The FEM solvers build H column by column: a kept terminal at unit
  potential (lift) or a flipped (tied) terminal with unit flux load, every other input zero.
- Mirror planes: solvers compute drawn-half fluxes. Do every pivot / Schur solve on drawn-half values, then scale the
  rows by the mirror factors (`mirror_rows`); flux targets given as unfolded totals enter as `mirror_drawn(target,
  factor)`. Mixed factors make the unfolded Maxwell matrix nonsymmetric (row scaling): that is the convention, not an
  error.
"""
import numpy as np

TERMINAL_COLUMNS = ('terminal_i', 'terminal_j')   # index columns of matrix_table
# a pivot / Schur block whose 2-norm condition number exceeds this is singular in float64 for our purposes (a floating
# terminal without capacitance / conductance to anything, a duplicate terminal, a zero response column)
_SINGULAR_CONDITION = 1.0e12


def _square(matrix, what):
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f'{what} must be a square 2D matrix, got shape {matrix.shape}')
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f'{what} has non-finite entries')
    return matrix


def _float_dtype(*arrays):
    """float64 / complex128 result dtype of the arrays (integer inputs promote to float64)."""
    return np.result_type(np.float64, *arrays)


def _checked_inverse(block, what):
    """Inverse of a small dense block; ValueError when it is singular (condition > _SINGULAR_CONDITION)."""
    if block.size == 0:
        return np.zeros(block.shape, dtype=_float_dtype(block))
    singular_values = np.linalg.svd(block, compute_uv=False)   # descending; no 0 / 0 warning of np.linalg.cond
    if not singular_values[-1] > singular_values[0] / _SINGULAR_CONDITION:
        condition = singular_values[0] / singular_values[-1] if singular_values[-1] > 0.0 else np.inf
        raise ValueError(f'{what} is singular (condition number {condition:.3g}): a terminal without coupling to any '
                         'other or to the reference, or two terminals that are the same')
    return np.linalg.inv(block.astype(_float_dtype(block), copy=False))


def _flip_mask(flip, size):
    flip = np.asarray(flip)
    if flip.dtype != np.bool_ or flip.shape != (size,):
        raise ValueError(f'flip must be a boolean mask of length {size}, got {flip.dtype} {flip.shape}')
    return flip


def principal_pivot(matrix, flip):
    """Principal pivot transform of a square matrix on the flagged indices: y = M x becomes y' = M' x' where x' and y'
    are x and y with the flagged entries exchanged (index order kept). An involution: principal_pivot(principal_pivot(
    M, f), f) == M. Maxwell -> hybrid and hybrid -> Maxwell are the same call. ValueError when the pivot block
    M[f, f] is singular."""
    matrix = _square(matrix, 'pivot matrix')
    flip = _flip_mask(flip, matrix.shape[0])
    pivot, rest = np.flatnonzero(flip), np.flatnonzero(~flip)
    result = matrix.astype(_float_dtype(matrix), copy=True)
    if pivot.size == 0:
        return result
    inverse = _checked_inverse(matrix[np.ix_(pivot, pivot)], f'pivot block of terminals {pivot.tolist()}')
    across = inverse @ matrix[np.ix_(pivot, rest)]            # M_pp^-1 M_pr
    back = matrix[np.ix_(rest, pivot)] @ inverse              # M_rp M_pp^-1
    result[np.ix_(pivot, pivot)] = inverse
    result[np.ix_(pivot, rest)] = -across
    result[np.ix_(rest, pivot)] = back
    result[np.ix_(rest, rest)] = matrix[np.ix_(rest, rest)] - matrix[np.ix_(rest, pivot)] @ across
    return result


def mirror_rows(matrix, mirror_factors):
    """Rows of a drawn-half matrix scaled to unfolded totals: mirror_factors[i] * matrix[i, :] (factors >= 1, one per
    terminal; None: the matrix unchanged, as a float copy)."""
    matrix = np.asarray(matrix)
    result = matrix.astype(_float_dtype(matrix), copy=True)
    if mirror_factors is None:
        return result
    factors = _mirror_factors(mirror_factors, matrix.shape[0])
    result *= factors.reshape((-1,) + (1,) * (matrix.ndim - 1))
    return result


def mirror_drawn(values, mirror_factors):
    """Unfolded per-terminal totals (fluxes, flux targets; leading axis = terminal) -> their drawn-half values
    (values / factor). None: unchanged (float copy)."""
    values = np.asarray(values)
    result = values.astype(_float_dtype(values), copy=True)
    if mirror_factors is None:
        return result
    factors = _mirror_factors(mirror_factors, values.shape[0])
    result /= factors.reshape((-1,) + (1,) * (values.ndim - 1))
    return result


def _mirror_factors(mirror_factors, size):
    factors = np.asarray(mirror_factors, dtype=np.float64)
    if factors.shape != (size,) or not np.all(np.isfinite(factors)) or np.any(factors < 1.0):
        raise ValueError(f'mirror factors must be {size} finite values >= 1, got {mirror_factors!r}')
    return factors


def maxwell_from_hybrid(hybrid, flip, mirror_factors=None):
    """Maxwell matrix of a drawn-half hybrid matrix (flip: the terminals whose columns were unit flux loads and whose
    rows are potentials), rows scaled to unfolded totals by the mirror factors (None: no mirror plane)."""
    return mirror_rows(principal_pivot(hybrid, flip), mirror_factors)


def mutual_from_maxwell(maxwell):
    """Mutual (lumped-element) convention of a Maxwell matrix: diagonal = coupling to the reference C_g,i = sum_j C_ij,
    off-diagonal = element between i and j, -C_ij."""
    maxwell = _square(maxwell, 'Maxwell matrix')
    mutual = -maxwell.astype(_float_dtype(maxwell), copy=True)
    np.fill_diagonal(mutual, maxwell.sum(axis=1))
    return mutual


def maxwell_from_mutual(mutual):
    """Inverse of mutual_from_maxwell: C_ij = -mutual_ij (i != j), C_ii = mutual_ii + sum_{j != i} mutual_ij."""
    mutual = _square(mutual, 'mutual matrix')
    maxwell = -mutual.astype(_float_dtype(mutual), copy=True)
    np.fill_diagonal(maxwell, mutual.sum(axis=1))
    return maxwell


class UnitSolve:
    """Schur solve of the unit amplitudes of superposed bases (tensor meshes: no dof ties, so a floating / charge /
    current-driven terminal is a basis at 1 V whose amplitude makes its flux hit a target).

    response: (m, n) flux of each of the m non-voltage terminals per unit amplitude of each of the n bases (drawn-half
    values). The bases are ordered known first, then the m free ones, the free basis k belonging to response row k
    (the terminal's own 1 V basis). The free block is checked and inverted once here, so per-step calls cost two small
    matrix products. ValueError when the free block is singular."""

    def __init__(self, response):
        response = np.asarray(response)
        if response.ndim != 2 or response.shape[1] < response.shape[0]:
            raise ValueError(f'unit response must be (m terminals, n >= m bases), got shape {response.shape}')
        if not np.all(np.isfinite(response)):
            raise ValueError('unit response has non-finite entries')
        self.n_free = response.shape[0]
        self.n_known = response.shape[1] - self.n_free
        self._known_response = response[:, :self.n_known]
        self._free_inverse = _checked_inverse(response[:, self.n_known:], 'free-terminal response block')

    def __call__(self, base, targets, known):
        """All n amplitudes (known, then free) for the base flux (every basis at 0), the flux targets of the m
        terminals and the known amplitudes. A trailing axis (steps / sweep values) on any argument is broadcast."""
        known, base, targets = np.asarray(known), np.asarray(base), np.asarray(targets)
        if (known.shape[:1] != (self.n_known,) or base.shape[:1] != (self.n_free,)
                or targets.shape[:1] != (self.n_free,)):
            raise ValueError(f'unit solve needs {self.n_known} known amplitudes and {self.n_free} base fluxes / '
                             f'targets, got shapes {known.shape}, {base.shape}, {targets.shape}')
        tail = np.broadcast_shapes(known.shape[1:], base.shape[1:], targets.shape[1:])
        known, base, targets = (_with_tail(array, tail) for array in (known, base, targets))
        rhs = targets - base
        if self.n_known:
            rhs = rhs - np.tensordot(self._known_response, known, axes=1)
        free = np.tensordot(self._free_inverse, rhs, axes=1)
        known = np.broadcast_to(known, (self.n_known,) + free.shape[1:])
        return np.concatenate([known.astype(free.dtype, copy=False), free], axis=0)


def _with_tail(array, tail):
    """array (lead, ...) reshaped to (lead, 1, ..., *its own trailing axes) so it broadcasts against tail."""
    return array.reshape(array.shape[:1] + (1,) * (len(tail) - (array.ndim - 1)) + array.shape[1:])


def solve_units(response, base, targets, known):
    """One-off UnitSolve(response)(base, targets, known): the n basis amplitudes (known, then the m free ones whose
    terminals reach their flux targets)."""
    return UnitSolve(response)(base, targets, known)


def matrix_table(names, matrix, quantity, unit, complex_split=None, index_columns=TERMINAL_COLUMNS):
    """Result table of a terminal matrix, shaped like the magnetic inductance / impedance features: one row per (i, j)
    entry, plus 'names' and the full matrix. Real matrix: column `quantity` [unit], key 'matrix'. Complex matrix:
    complex_split = (im_quantity, im_unit, im_scale) gives the real part as `quantity` [unit] and imag * im_scale as
    im_quantity [im_unit] (admittance: ('conductance', 'S'), ('capacitance', 'F', 1 / omega)), one full-matrix key per
    part named after it. A complex matrix without complex_split raises (no silent drop of the imaginary part)."""
    names = [str(name) for name in names]
    matrix = np.asarray(matrix)
    n = len(names)
    if matrix.shape != (n, n):
        raise ValueError(f'matrix shape {matrix.shape} does not match {n} terminal names')
    pairs = [(i, j) for i in range(n) for j in range(n)]
    if complex_split is None:
        if np.iscomplexobj(matrix):
            raise ValueError(f'complex {quantity} matrix needs complex_split (name, unit, scale of the imaginary part)')
        values = matrix.astype(np.float64)
        return {'kind': 'table', 'columns': [*index_columns, quantity], 'units': ['', '', unit],
                'rows': [[names[i], names[j], float(values[i, j])] for i, j in pairs],
                'names': names, 'matrix': values.tolist()}
    im_quantity, im_unit, im_scale = complex_split
    if im_quantity == quantity:
        raise ValueError(f'complex_split must name its part differently from {quantity!r}')
    real, imag = matrix.real.astype(np.float64), matrix.imag.astype(np.float64) * float(im_scale)
    return {'kind': 'table', 'columns': [*index_columns, quantity, im_quantity], 'units': ['', '', unit, im_unit],
            'rows': [[names[i], names[j], float(real[i, j]), float(imag[i, j])] for i, j in pairs],
            'names': names, quantity: real.tolist(), im_quantity: imag.tolist()}
