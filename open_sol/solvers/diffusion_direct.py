"""DiffusionDirectSolver, the PCGSolver protocol of the DiffusionSystem / FEM systems over a sparse_direct runtime (one
real factor per assembly, exact solves), and ExactSolveRecord, the record it shares with banded. numpy only at module
level."""
import math
import time

import numpy as np

from .cudss_factor import CUDSS_REFUSALS, is_cudss_factor, release_factor
from .direct_estimates import SPLU_LIMIT_UNKNOWNS, diffusion_size_issue
from .host_direct import (HOST_DIRECT_BACK_ENDS, HOST_DIRECT_REFUSALS, host_direct_factorization,
                          host_direct_values_factorization, is_host_direct_factor)
from .residual_check import remembers_matrix
from .sparse_direct import (CUDSS_BACK_ENDS, Factorization, SparseDirectSolver, cudss_factorization, factorize_host,
                            grid_nested_dissection, require_backend_operator)
from .step_times import FACTORISE, timed


class ExactSolveRecord:
    """PCGSolver-protocol record of the exact (direct) DiffusionSystem solvers (BandedSolver, DiffusionDirectSolver):
    the stop-rule / count attributes and the host solve tail (solution write, counts, optional residual)."""

    precision = 'double'

    def _init_exact_record(self):
        self.tolerance = 0.0          # direct: no stop rule (DiffusionSystem tol / max_iter setters land here)
        self.max_iterations = 1
        self.compute_residual = False
        self.n_solves = 0
        self.last_iters = 0
        self.last_converged = True
        self.last_residual = float('nan')
        self.last_warning = None      # never set: a singular / indefinite operator raises at factorize
        self.n_unconverged = 0

    def _host_rhs(self, rhs):
        """Host float64 copy of a flat rhs of the backend."""
        return np.asarray(rhs.get() if self.backend == 'gpu' else rhs, dtype=np.float64)

    def _finish_host_solve(self, host_rhs, host_solution, solution, host_operator) -> None:
        """solution[...] = host_solution (one transfer on the gpu), the counts, and with compute_residual the relative
        residual of host_operator (None: not kept)."""
        if self.backend == 'gpu':
            solution.set(host_solution.astype(solution.dtype, copy=False))
        else:
            solution[...] = host_solution
        self.n_solves += 1
        self.last_iters = 1
        if self.compute_residual and host_operator is not None:
            rhs_norm = float(np.linalg.norm(host_rhs))
            residual = float(np.linalg.norm(host_rhs - host_operator @ host_solution))
            self.last_residual = residual / rhs_norm if rhs_norm > 0.0 else residual


class DiffusionDirectSolver(ExactSolveRecord):
    """The PCGSolver protocol of core.fv_diffusion.DiffusionSystem (and the FEM systems) over a SparseDirectSolver
    runtime: one real float64 factor per assembly (factorize), exact solves (solve); factorisations counted on the
    runtime. Host SuperLU (gpu backend: the CSR and rhs / solution move per call) or, back_end cudss / cudss_mixed, a
    real cuDSS Cholesky (LDL^T if it fails; cudss_mixed: a float32 LDL^T, never a float32 Cholesky) refactorised on the
    kept plan while the pattern holds, solves on the device; on the host direct back ends a MUMPS LDL^T / PARDISO
    Cholesky (LDL^T if it fails; mixed: a float32 LDL^T) refactorised on the kept analysis, solves on the host;
    cusolver_qr is refused. unsymmetric: a general LU on every back end."""

    ignores_preconditioner = True   # factorize ignores it: a DiffusionSystem keeps no Jacobi diagonal for it

    def __init__(self, runtime):
        if not isinstance(runtime, SparseDirectSolver):
            raise TypeError(f'DiffusionDirectSolver needs a SparseDirectSolver, got {type(runtime).__name__}')
        self.runtime = runtime
        self.backend = runtime.backend
        self.label = runtime.label
        self._init_exact_record()
        self._factor = None
        self._host_operator = None
        self._device_operator = None   # cuDSS with compute_residual: the assembled cupyx CSR
        # (values, indptr, indices) of a defer_check factorisation until its first solve judged it: a miss of an 'auto'
        # runtime factorises them on SuperLU (solve)
        self._unchecked = None
        # window cell shape of a tensor-grid DiffusionSystem (its prepare; None elsewhere): a 3D window starts SuperLU
        # from grid_nested_dissection instead of minimum degree (fill ~ n^(4/3) on 7-point stencils)
        self.grid_shape = None
        # False: every factorize path asks cuDSS / MUMPS / PARDISO for a symmetric indefinite LDL^T instead of the SPD
        # request, the kind of a shifted pencil that refactorises the detached factor (mechanics stress stiffening)
        self.positive_definite = True
        # True: the owner vouches that every operator handed to factorize is symmetric (a DiffusionSystem's A_solve, an
        # FEM diffusion operator: shared face / element terms), so a cuDSS factor skips the device symmetry check and
        # its transpose map (factorize_device_csr symmetric_known: 4 B per stored entry kept, the plan's int64 keys);
        # False (default, e.g. MagneticFEMSystem): checked; the 2D ElasticSystem vouches before each factorize
        self.symmetric_known = False
        # True: the operators are not symmetric (a Hall conductivity tensor: FEMDiffusionSystemCommon.set_unsymmetric):
        # every factorize path asks for a general LU instead of a Cholesky / LDL^T, which would read one triangle
        self.unsymmetric = False

    @property
    def flow_step(self):
        """Box of the runtime in the run times (step_times), None for one that a physics made itself."""
        return getattr(self.runtime, 'flow_step', None)

    def _kind(self) -> dict:
        """The factorisation options of the operators: general LU, SPD, or symmetric indefinite."""
        definite = self.positive_definite and not self.unsymmetric
        return {'real': True, 'symmetric': not (definite or self.unsymmetric), 'positive_definite': definite}

    def _refuse_symmetric_only(self) -> None:
        if self.unsymmetric:
            raise ValueError(f'{self.label()}: a factorisation of values vouched for as symmetric was asked of an '
                             'unsymmetric operator')

    def _refuse_cusolver_qr(self, back_end) -> None:
        if back_end == 'cusolver_qr':
            raise ValueError(f"{self.label()}: diffusion systems factorise with host SuperLU, cuDSS, MUMPS or PARDISO; "
                             "back_end 'cusolver_qr' is not supported here (use 'auto', 'scipy_splu', 'cudss', "
                             f"'cudss_mixed' or one of {', '.join(HOST_DIRECT_BACK_ENDS)})")

    @remembers_matrix
    @timed(FACTORISE)
    def factorize(self, operator, preconditioner=None, n_unknowns=None) -> None:
        """Real factor of the assembled SPD (unsymmetric: general) CSR (scipy on the cpu backend, cupyx on the gpu):
        host SuperLU, cuDSS on its back ends or MUMPS / PARDISO on theirs (the previous factor refactorised: plan /
        analysis reuse); preconditioner ignored."""
        self._unchecked = None
        self.runtime.hint_unknowns(operator.shape[0])   # a cpu 'auto' decides SuperLU / PARDISO by this size
        back_end = self.runtime.back_end
        self._refuse_cusolver_qr(back_end)
        require_backend_operator(self.label(), self.backend, operator)
        on_host = isinstance(operator.data, np.ndarray)
        if back_end in CUDSS_BACK_ENDS:   # gpu backend only (backend_misfit): no host round trip of the values (H1)
            self._factor = self.runtime.factorize_device_csr(
                operator, previous=self._factor, symmetric_known=self.symmetric_known and not self.unsymmetric,
                **self._kind())
            self._device_operator = operator if self.compute_residual else None
            return
        if back_end in HOST_DIRECT_BACK_ENDS:
            self._factorize_host_direct(operator if on_host else operator.get())
            return
        self._factorize_superlu(operator if on_host else operator.get())

    @remembers_matrix
    @timed(FACTORISE)
    def factorize_host_operator(self, host_operator, symmetric_known=False, defer_check=False) -> None:
        """factorize of a host scipy operator on either backend, no device copy made: cuDSS and the host direct back
        ends take it as it is (symmetric_known: a canonical symmetric CSR, the canonicalising copy and asymmetry check
        skipped; host direct: its values refresh the kept analysis, defer_check as refactorize_values), else SuperLU."""
        if symmetric_known:
            self._refuse_symmetric_only()
        self._unchecked = None
        self.runtime.hint_unknowns(host_operator.shape[0])   # a cpu 'auto' decides SuperLU / PARDISO by this size
        back_end = self.runtime.back_end
        self._refuse_cusolver_qr(back_end)
        if back_end in HOST_DIRECT_BACK_ENDS:
            self._factorize_host_direct(host_operator, symmetric_known=symmetric_known, defer_check=defer_check)
            if defer_check and is_host_direct_factor(self._factor):
                csr = host_operator.tocsr()
                self._unchecked = (csr.data, csr.indptr, csr.indices)
            return
        if back_end in CUDSS_BACK_ENDS:
            start = time.perf_counter()
            try:
                factor = cudss_factorization(host_operator, back_end, previous=self._factor,
                                             symmetric_known=symmetric_known, **self._kind())
                self._factor = self.runtime.counted(factor, start)
                self._device_operator = None
                return
            except CUDSS_REFUSALS as error:   # an 'auto' runtime: host SuperLU from now on (B1b)
                if not self.runtime.fall_back(error, host_operator.shape[0]):
                    raise
        self._factorize_superlu(host_operator)

    @remembers_matrix
    @timed(FACTORISE)
    def factorize_device_values(self, values, indptr, indices, defer_check=False) -> None:
        """factorize of a canonical symmetric CSR given as device values (cupy (nnz,)) on the host pattern (indptr,
        indices) (gpu backend): cuDSS through SparseDirectSolver.factorize_values (a factor of the same options
        refreshed on the device: no host CSR once planned on that pattern; defer_check: the next solve checks it; a
        refusal of an 'auto' runtime: its host SuperLU, B1b), the other back ends a host copy
        (factorize_host_operator)."""
        import cupy as cp
        import scipy.sparse
        self._refuse_symmetric_only()
        n_rows = len(indptr) - 1
        if self.runtime.back_end in CUDSS_BACK_ENDS:
            factor = self.runtime.factorize_values(values, indptr, indices, previous=self._factor,
                                                   defer_check=defer_check, **self._kind())
            self._factor, self._device_operator, self._host_operator = factor, None, None
            self._unchecked = (values, indptr, indices) if defer_check and is_cudss_factor(factor) else None
            if not is_cudss_factor(factor):   # the runtime fell back to host SuperLU (B1b)
                factor.host_arrays = True
                if self.compute_residual:
                    self._host_operator = scipy.sparse.csr_matrix((cp.asnumpy(values), indices, indptr),
                                                                  shape=(n_rows, n_rows))
            return
        host_operator = scipy.sparse.csr_matrix((cp.asnumpy(values), indices, indptr), shape=(n_rows, n_rows))
        self.factorize_host_operator(host_operator, symmetric_known=True, defer_check=defer_check)

    @timed(FACTORISE)
    def _factorize_superlu(self, host_operator) -> None:
        """Host SuperLU of a host scipy operator, counted on the runtime: the runtime's kept order of this pattern,
        else (3D window) nested dissection, else minimum degree, the order kept for the next assembly."""
        n_unknowns = int(host_operator.shape[0])
        if n_unknowns > SPLU_LIMIT_UNKNOWNS:   # validation's diffusion_size_issue refuses 3D earlier
            raise ValueError(f'{self.label()}: {diffusion_size_issue(n_unknowns)[1]}')
        host_csr = host_operator.tocsr()
        start = time.perf_counter()
        orderings = self.runtime.orderings
        ordering = orderings.lookup(host_csr)
        if (ordering is None and self.grid_shape is not None and len(self.grid_shape) == 3
                and math.prod(self.grid_shape) == n_unknowns):
            ordering = grid_nested_dissection(self.grid_shape)
            orderings.remember(host_csr, ordering)
        if ordering is None:   # minimum degree, its order kept
            factor = factorize_host(host_csr, real=True, orderings=orderings,
                                    pivot_threshold=self.runtime.pivot_threshold)
        else:
            factor = factorize_host(host_csr, real=True, ordering=ordering,
                                    pivot_threshold=self.runtime.pivot_threshold)
        factor.host_arrays = True
        self._factor = self.runtime.counted(factor, start)
        self._host_operator = host_csr if self.compute_residual else None

    def _factorize_host_direct(self, host_operator, symmetric_known=False, defer_check=False) -> None:
        """MUMPS / PARDISO factor of a host scipy operator (real, positive_definite: PARDISO Cholesky, MUMPS LDL^T),
        counted on the runtime; the previous host direct factor refactorised on its kept analysis (symmetric_known: by
        its values on the identity-matched pattern, defer_check). SPLU_LIMIT_UNKNOWNS applies; refusals raise, unless
        a cpu 'auto' chose PARDISO: host SuperLU from then on (SparseDirectSolver.fall_back)."""
        try:
            self._factorize_host_direct_once(host_operator, symmetric_known, defer_check)
        except HOST_DIRECT_REFUSALS as error:
            if not self.runtime.fall_back(error, host_operator.shape[0]):
                raise
            release_factor(self._factor)
            self._factor = None
            self._factorize_superlu(host_operator)

    def _factorize_host_direct_once(self, host_operator, symmetric_known, defer_check) -> None:
        """_factorize_host_direct without the fallback."""
        back_end = self.runtime.back_end
        n_unknowns = int(host_operator.shape[0])
        if n_unknowns > SPLU_LIMIT_UNKNOWNS:   # validation's diffusion_size_issue refuses 3D earlier
            raise ValueError(f'{self.label()}: {diffusion_size_issue(n_unknowns, back_end=back_end)[1]}')
        start = time.perf_counter()
        previous = self._factor if is_host_direct_factor(self._factor) else None
        kind = self._kind()   # positive_definite False: LDL^T, as a pencil refactorising the detached factor
        if symmetric_known:   # a canonical symmetric CSR (FEM Newton tangents): no copy, compare or asymmetry check
            csr = host_operator.tocsr()
            factor = host_direct_values_factorization(csr.data, csr.indptr, csr.indices, back_end, previous=previous,
                                                      symmetric_known=True, defer_check=defer_check, **kind)
        else:
            factor = host_direct_factorization(host_operator, back_end, previous=previous, **kind)
        factor.host_arrays = True
        self._factor = self.runtime.counted(factor, start)
        self._host_operator = host_operator.tocsr() if self.compute_residual else None
        self._device_operator = None

    def release_factor(self) -> None:
        """Drop the factor (a cuDSS factor's device memory, outside the cupy pool, or a MUMPS / PARDISO factor's
        library memory, freed now); the next solve needs a factorize. Counters stay."""
        factor, self._factor = self._factor, None
        release_factor(factor)
        self._host_operator = self._device_operator = self._unchecked = None

    def detach_factor(self):
        """The factor (None without one), forgotten here without a release: the caller owns it now (releases it, or
        hands it as previous= to a factorisation that refactorises it in place); the next solve needs a factorize."""
        factor, self._factor = self._factor, None
        self._host_operator = self._device_operator = self._unchecked = None
        return factor

    def solve(self, rhs, solution, reference=None) -> None:
        """solution[...] = A^-1 rhs (flat arrays of the backend); reference ignored (exact solve). The first solve after
        a defer_check factorisation judges its factor: on a miss an 'auto' runtime falls back to SuperLU for good
        (SparseDirectSolver.fall_back) and solves again there, a chosen back end raises."""
        if self._factor is None:
            raise RuntimeError(f'{self.label()}: factorize before solve')
        if self._unchecked is None:
            self._solve(rhs, solution)
            return
        try:
            self._solve(rhs, solution)
            if rhs.any():   # a zero rhs judges nothing
                self._unchecked = None
            return
        except CUDSS_REFUSALS + HOST_DIRECT_REFUSALS as error:
            values, indptr, indices = self._unchecked
            if not self.runtime.fall_back(error, len(indptr) - 1):
                raise
        import scipy.sparse
        from ..core.backend import to_host
        self._factor = self._unchecked = None   # the factor was released by the failed check
        self._factorize_superlu(scipy.sparse.csr_matrix((to_host(values), indices, indptr),
                                                        shape=(len(indptr) - 1,) * 2))
        self._solve(rhs, solution)

    def _solve(self, rhs, solution) -> None:
        """solve on the current factor."""
        if is_host_direct_factor(self._factor):   # MUMPS / PARDISO: host solve (one transfer each way on the gpu)
            host_rhs = self._host_rhs(rhs)
            self._finish_host_solve(host_rhs, self._factor.solve_host(host_rhs), solution, self._host_operator)
            return
        if not isinstance(self._factor, Factorization):   # cuDSS: device in, device out
            self._solve_on_device(rhs, solution)
            return
        host_rhs = self._host_rhs(rhs)
        host_solution = self._factor._lu_solve(host_rhs)   # through the factor's elimination order
        self._finish_host_solve(host_rhs, host_solution, solution, self._host_operator)

    def _solve_on_device(self, rhs, solution) -> None:
        """solution[...] = A^-1 rhs by the cuDSS factor (cupy arrays; float64 solve, cast to the solution dtype)."""
        import cupy as cp
        device_rhs = cp.asarray(rhs, dtype=cp.float64)
        device_solution = self._factor.solve(device_rhs)
        solution[...] = device_solution.astype(solution.dtype, copy=False)
        self.n_solves += 1
        self.last_iters = 1
        if self.compute_residual and self._device_operator is not None:
            rhs_norm = float(cp.linalg.norm(device_rhs))
            residual = float(cp.linalg.norm(device_rhs - self._device_operator.astype(cp.float64) @ device_solution))
            self.last_residual = residual / rhs_norm if rhs_norm > 0.0 else residual

    def work_counters(self) -> dict:
        """The runtime's counters plus the solves of this system."""
        return dict(self.runtime.work_counters(), solves=self.n_solves)
