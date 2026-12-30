"""The true relative residual ||b - A x|| / ||b|| of the solves of a run, for the comparison of solver choices
(method_compare): inside `collecting()` every solve of a linear solver box whose runtime has matrix, right-hand side and
solution at hand is followed by one product with A, in double precision. Off (the normal case) nothing is computed or
kept. The time of the products is a phase of its own in the run times, CHECK_PHASE of the output, in no solver's box.

A direct factor gets its matrix by `remembers_matrix` on the factorise methods. Where the caller changed the matrix in
place since then, or gave no matrix (a pencil), the solve is not judged: a step that is missing in the result of
`collecting` is not known."""
import contextlib
import functools

from .step_times import FACTORISE, SET_UP, SOLVE, active_clock

CHECK_PHASE = 'check of the solves'
_BLOCK_ENTRIES = 2 ** 22   # of a matrix in single precision, converted at a time
_found = None   # {step key: {'last', 'largest', 'solves'}} while a run is checked


@contextlib.contextmanager
def collecting():
    """Check the solves of the block -> {step key: {'last': residual of the last solve, 'largest', 'solves'}}."""
    global _found
    previous, _found = _found, {}
    try:
        yield _found
    finally:
        _found = previous


def wanted(flow_step) -> bool:
    """Whether the solves of this box are to be checked: no eigenvalue search, whose solves are inner steps."""
    return _found is not None and flow_step is not None and not flow_step.endswith(':eigen')


def is_outer(flow_step) -> bool:
    """Whether a solve that starts now is one the caller asked for: not the probe of a factorisation, not a solve inside
    another one of the same box (coarse level, refinement)."""
    times = active_clock()
    return times is not None and not (times.innermost()[0] == flow_step
                                      and times.innermost()[1] in (SET_UP, FACTORISE, SOLVE))


class RememberedMatrix:
    """A matrix (scipy / cupyx sparse, or (values, indptr, indices) of a CSR) with two sums that tell later whether
    its values are still the same."""

    def __init__(self, matrix):
        self.matrix = matrix
        self._values = matrix[0] if isinstance(matrix, tuple) else matrix.data
        self._sums = self._current_sums()

    def _current_sums(self):
        values = self._values.ravel()
        return complex(values.sum()), complex(values.dot(values))

    def product(self, vector):
        """A x in double precision, None when the matrix has changed since."""
        if self._current_sums() != self._sums:
            return None
        matrix = self.matrix
        if isinstance(matrix, tuple):
            values, indptr, indices = matrix
            sparse = _sparse_of(values)
            matrix = sparse.csr_matrix((values, _like(indices, values), _like(indptr, values)),
                                       shape=(len(indptr) - 1,) * 2)
        double = 'complex128' if matrix.dtype.kind == 'c' else 'float64'
        vector = _like(vector, self._values)
        vector = vector.astype('complex128' if vector.dtype.kind == 'c' else 'float64', copy=False)
        if matrix.dtype == double:
            return matrix @ vector
        matrix, n_rows = matrix.tocsr(), matrix.shape[0]   # by blocks of rows: no second matrix in memory
        step = max(_BLOCK_ENTRIES * n_rows // max(matrix.nnz, 1), 1)
        return _array_module(vector).concatenate([matrix[first:first + step].astype(double) @ vector
                                                  for first in range(0, n_rows, step)])


def remembers_matrix(method):
    """Decorator of a factorise method (self, matrix, ...) or (self, values, indptr, indices, ...): the factor it
    returns, or leaves in self._factor, knows its matrix while the solves are checked."""
    @functools.wraps(method)
    def call(self, matrix, *args, **kwargs):
        result = method(self, matrix, *args, **kwargs)
        if wanted(self.flow_step):
            factor = self._factor if result is None else result
            if hasattr(factor, 'checked_matrix'):
                factor.checked_matrix = RememberedMatrix(matrix if hasattr(matrix, 'tocsr') else (matrix, *args[:2]))
        return result
    return call


def note(flow_step, matrix, rhs, solution) -> None:
    """Record the residual of one solve; matrix: a RememberedMatrix, or product(x) -> A x; rhs, solution (n,) or
    (n, k): the largest of the columns."""
    times = active_clock()
    if times is None:
        return
    with times.span('output', CHECK_PHASE, sync=True):
        product = getattr(matrix, 'product', matrix)(solution)
        if product is None:
            return
        rhs = _like(rhs, product).reshape(product.shape[0], -1)
        residual = rhs - product.reshape(rhs.shape)
        sizes, errors = ((abs(block) ** 2).sum(axis=0, dtype='float64').tolist() for block in (rhs, residual))
        relative = [(error / size) ** 0.5 for error, size in zip(errors, sizes) if size > 0.0]
        if not relative:   # b = 0: no relative residual
            return
        entry = _found.setdefault(flow_step, {'last': 0.0, 'largest': 0.0, 'solves': 0})
        entry['last'] = max(relative)
        entry['largest'] = max(entry['largest'], entry['last'])
        entry['solves'] += len(relative)


def _on_device(array) -> bool:
    return type(array).__module__.partition('.')[0] == 'cupy'


def _array_module(array):
    if _on_device(array):
        import cupy
        return cupy
    import numpy
    return numpy


def _like(array, other):
    """`array` where `other` lives (host or device)."""
    if _on_device(other):
        import cupy
        return cupy.asarray(array)
    return array.get() if _on_device(array) else array


def _sparse_of(array):
    if _on_device(array):
        import cupyx.scipy.sparse
        return cupyx.scipy.sparse
    import scipy.sparse
    return scipy.sparse
