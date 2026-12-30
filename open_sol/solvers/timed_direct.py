"""TimedDirectSolver: the SparseDirectSolver of a solver role, whose factorisations and solves are spans of its box in the
run times (step_times). sparse_direct, cudss_factor and host_direct are hashed by core.time_profile, so the spans sit
around them: the factorise entry points are overridden, and a factor of this runtime becomes a timed subclass of its own
class (the same object: isinstance, its state and its lifetime do not change). A runtime that a physics makes itself is
a plain SparseDirectSolver: its time belongs to that physics' own work."""
from . import cudss_factor, residual_check
from .host_direct import HostDirectFactorization
from .residual_check import remembers_matrix
from .sparse_direct import Factorization, SparseDirectSolver
from .step_times import FACTORISE, SOLVE, active_clock, count, span, timed


def _timed_solve(name):
    """The solve method `name` as a span; a block (n, k) counts as k solves (`first`: the right-hand side, but the
    operator of a recycled solve)."""
    takes_blocks = name in _SOLVES

    def solve(self, first, *args, **kwargs):
        method = getattr(super(self._timed_class, self), name)
        times = active_clock()
        if times is None:
            return method(first, *args, **kwargs)
        before = times.innermost()
        checked = residual_check.wanted(self.flow_step) and residual_check.is_outer(self.flow_step)
        with span(self.flow_step, SOLVE, queued=self._solve_is_queued(name)):
            if takes_blocks and times.innermost() != before and getattr(first, 'ndim', 1) == 2:
                count(self.flow_step, SOLVE, first.shape[1] - 1)
            result = method(first, *args, **kwargs)
        if checked and not takes_blocks and result[0] is not None and len(args) == 1 and not kwargs.get('transpose'):
            residual_check.note(self.flow_step, residual_check.RememberedMatrix(first), args[0], result[0])
        elif checked and takes_blocks and self.checked_matrix is not None and not args and not (
                kwargs.get('transpose') or kwargs.get('trans', 'N') != 'N'):
            residual_check.note(self.flow_step, self.checked_matrix, first, result)
        return result
    solve.__name__ = name
    return solve


def _timed_class(base, names):
    """Subclass of a factor class with timed solve methods (the ones of `names` that it has)."""
    def queued(self, name):   # raw cuDSS phases return at once; every other solve ends in host work or a blocking call
        return cudss_factor.RAW_SOLVE and name == 'solve' and cudss_factor.is_cudss_factor(self)

    timed_class = type(f'Timed{base.__name__}', (base,), {
        'flow_step': None, 'checked_matrix': None, '_solve_is_queued': queued, '__module__': __name__,
        **{name: _timed_solve(name) for name in names if hasattr(base, name)}})
    timed_class._timed_class = timed_class
    return timed_class


_SOLVES = ('solve', 'solve_host', 'solve_host_block', '_lu_solve')
_RECYCLED_SOLVES = ('solve_preconditioned', 'solve_preconditioned_host')   # (operator, rhs): GMRES on a kept factor
_TIMED_CLASSES = {base: _timed_class(base, _SOLVES + _RECYCLED_SOLVES)
                  for base in (Factorization, cudss_factor.CudssFactorization, HostDirectFactorization)}


def make_timed(factor, flow_step):
    """`factor` with its solves timed under `flow_step`; TypeError for a factor class unknown here."""
    base = type(factor)
    if base not in _TIMED_CLASSES.values():
        if base not in _TIMED_CLASSES:
            raise TypeError(f'timed_direct: no timed class for a {base.__name__}')
        factor.__class__ = _TIMED_CLASSES[base]
    factor.flow_step = flow_step
    factor.checked_matrix = None   # a refreshed factor is of another matrix (residual_check)
    return factor


class TimedDirectSolver(SparseDirectSolver):
    """SparseDirectSolver with a `flow_step` (module header)."""

    flow_step = None

    factorize = remembers_matrix(timed(FACTORISE)(SparseDirectSolver.factorize))
    factorize_host = remembers_matrix(timed(FACTORISE)(SparseDirectSolver.factorize_host))
    factorize_pencil = timed(FACTORISE)(SparseDirectSolver.factorize_pencil)
    factorize_device_csr = remembers_matrix(timed(FACTORISE)(SparseDirectSolver.factorize_device_csr))
    factorize_values = remembers_matrix(timed(FACTORISE)(SparseDirectSolver.factorize_values))

    def counted(self, factor, start):
        """SparseDirectSolver.counted, the way of every new or refreshed factor; its solves are timed from here on."""
        factor = super().counted(factor, start)
        return factor if self.flow_step is None else make_timed(factor, self.flow_step)
