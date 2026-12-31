"""NedelecKrylovSolver: GMRES(m) with a two-level p-multigrid preconditioner for the driven degree-2 Nedelec systems of
em_fdfd_3d on tetrahedra (the opt-in 'linear' solver type nedelec_krylov): the Galerkin degree-1 coarse operator P^T A P
(a PML shell kept at degree 2) factorised by a sparse_direct back end, hybrid (Hiptmair) smoothing on the degree-2 residual (damped Jacobi plus Jacobi
on the gradient potential space), every column of a frequency on one preconditioner; its memory items, run-time recipe
and coarse size rule."""
# Why: a direct factor of the degree-2 operator grows ~n^(4/3) in memory; the degree-1 (edge) system of the same mesh
# has ~1/5 of the unknowns and ~1/10 of the entries, so its factor fits where the full one does not, and it carries what
# Jacobi cannot fix in an indefinite Maxwell system with PML: the gradient (near-null) space and the propagating /
# resonant low modes. The embedding is exact (the degree-1 space lies in the degree-2 one; fem.dofs3d.
# nedelec_degree_prolongation gives P), so P^T A P is the degree-1 operator with ports, PML and sources' structure
# included, complex symmetric when A is.
# Equilibration: A^ = S A S with the caller's row scale S (fem3d: (|diag K| + k0^2 |diag M| + |diag B|)^-1/2), solved
# for y with x = S y; the coarse correction stays in the degree-1 space (prolongation S^-1 P, coarse P^T A P).
# Preconditioner (one V-cycle), every stage a minimal-residual step on the current residual r: a direction d, its image
# A^ d and x += a d, r -= a A^ d with a = damping (A^ d)^H r / |A^ d|^2 (the complex step that minimises |r - a A^ d|,
# so no stage can enlarge the residual). Stages: `smoothing_steps` Jacobi directions d = D^-1 r (D = |diag A^|,
# positive), one potential direction, the coarse correction d = S^-1 P (P^T A P)^-1 P^T S^-1 r, a potential direction
# and the Jacobi directions again. Why the potential directions (Hiptmair's hybrid smoother): the gradients of the
# degree-2 Lagrange edge bubbles lie in the degree-2 space but not in the degree-1 one, and on them A = -k0^2 M (curl
# 0), tiny against the curl-curl diagonal and of the opposite sign, so Jacobi neither damps them nor does the coarse
# level see them (closed TE10 guide, measured: two-grid contraction 1.03, 184 GMRES iterations without, 0.86 and 35
# with). The potential direction is d = G D_phi^-1 G^T r (G = fem.dofs3d.nedelec_gradient_matrix, exact gradients,
# S^-1 G in the equilibrated system; D_phi the signed diagonal of A_phi = G^T A G). Why minimal-residual steps instead
# of fixed Jacobi weights w / lambda_max(D^-1 A): with a PML the complex stretch puts eigenvalues of D^-1 A^ in the
# left half plane, where |1 - w mu| > 1 for every real w > 0: the fixed-weight V-cycle diverged on the PML dipole box
# (two-grid contraction 5.6, 3.0 with the hybrid sweeps; GMRES stalled at 0.156 after 500 iterations). The step a is
# complex and adapts to the residual, so the preconditioner is nonlinear: the Krylov loop is flexible GMRES (it keeps
# the preconditioned directions Z and forms x = Z y, as below).
# PML shell exact on the coarse level: the caller's prolongation may carry identity columns besides the degree-1 ones
# (fem3d: every degree-2 dof no window element reaches), so P^T A P holds the whole shell at degree 2. Why: with the
# shell only at degree 1 the V-cycle barely touched the shell rows (PML dipole box, 89 % shell rows, measured: residual
# reduction 0.81 there, two-grid contraction 0.988, GMRES 8.4e-3 after 500 iterations; a complex shift below improved
# it only to linear ~x0.5 per 25-50 iterations, 7.1e-6 after 500 at shift 1): the graded complex stretch makes the
# shell's high-order error neither smooth for the coarse level nor local for Jacobi. Cost: the shell is a layer a few
# cells thick, so its factor grows like a 2D one; the estimates book coarse unknowns as window edges plus the shell's
# degree-2 share (coarse_unknowns).
# Complex shift (shifted-Laplace, Erlangga-Vuik-Oosterlee for Helmholtz, its curl-curl twin for Maxwell), optional: the
# V-cycle (smoother, potential space and coarse factor) works on A_b = A + j shift k0^2 M (the caller's shift_operator
# X = k0^2 M on its numbering; border rows 0), GMRES on the true A, so the preconditioner approximates A_b^-1. Default
# 0 (unshifted: the coarse level is then the exact Galerkin operator, PML shell included; the closed TE10 guide took
# 29 / 41 / 55 iterations at shift 0 / 0.5 / 1, measured); a shift damps propagating modes the degree-1 window level
# misplaces, worth trying when GMRES stalls on electrically large windows.
# Krylov: GMRES(restart) with right preconditioning (the true residual is the minimised one, monotone; a short
# recurrence (COCG / COCR for complex symmetric systems) is cheaper per iteration but stagnates or breaks down on these
# indefinite PML systems, and the multigrid preconditioner is not symmetric with Jacobi sweeps), classical Gram-Schmidt
# with one re-orthogonalisation (two matrix products per iteration: GPU-friendly), Givens on the host. A column stops
# at relative residual tolerance; max_iterations without it raises (no silent garbage). Backends: the cpu runs numpy /
# scipy, the gpu the operator, prolongation and Krylov vectors in cupy (a cuDSS coarse factor solves on the device; host
# back ends through solve_host: one host round trip per V-cycle). gpu host syncs per iteration: one transfer of the
# Hessenberg column and norm (the minimal-residual steps keep their step on the device).
import math
import time

import numpy as np

from . import residual_check
from .step_times import SET_UP, SOLVE, timed

COARSE_BACK_ENDS = ('auto', 'scipy_splu', 'cudss', 'cudss_mixed', 'mumps', 'pardiso')
ITERATIONS_GUESS = 60         # GMRES iterations per column (run-time recipe; uncalibrated)
COARSE_YEE_FRACTION = 0.08    # coarse factor size / the degree-2 operator's Yee-equivalent unknowns (edges / 2 (edges +
                              # faces) ~ 0.19 times the YEE_EQUIVALENT_UNKNOWNS ratio 1.5 / 3.5)
DEGREE1_ROW_ENTRIES = 18      # stored entries per degree-1 Nedelec row (as definition_fdfd3d)
DEGREE1_YEE_EQUIVALENT = 1.5  # Yee unknowns per degree-1 / degree-2 Nedelec unknown (fem3d YEE_EQUIVALENT_UNKNOWNS;
DEGREE2_YEE_EQUIVALENT = 3.5  # runtimes import only solvers and core)
# item labels (the solve method's steps name them): run-time recipe, memory items made per GMRES solve (the rest of
# memory_items is made by prepare)
ITERATIONS_ITEM = 'GMRES iterations (smoothing, products, Gram-Schmidt)'
GMRES_BASIS_ITEM = 'GMRES basis and directions'
SMOOTHER_VECTORS_ITEM = 'smoother vectors (diagonal, iterate, residuals)'
COARSE_FACTOR_ITEM = 'coarse factor'


def coarse_back_end(choice, backend) -> str:
    """The sparse_direct back end of the coarse factor: 'auto' -> 'cudss' on the gpu with nvmath-python, else
    'scipy_splu'; others as given."""
    if choice != 'auto':
        return choice
    if backend == 'gpu':
        from .cudss_factor import cudss_available
        if cudss_available():
            return 'cudss'
    return 'scipy_splu'


class NedelecKrylovSolver:
    """Runtime of the nedelec_krylov type (module header): tolerance (relative residual per column), max_iterations,
    restart (GMRES basis), smoothing_steps, damping (x the minimal-residual step), coarse_back_end, backend
    'cpu' / 'gpu'. prepare(operator, row_scale, prolongation, symmetric) -> a factor-like KrylovSolve (solve_host /
    solve_host_block); the coarse factor is kept and refactorised in place by the next frequency where its back end can
    (release() frees it)."""

    back_end = 'nedelec_krylov'

    def __init__(self, tolerance=1e-8, max_iterations=2000, restart=60, smoothing_steps=2, damping=1.0,
                 coarse_back_end_choice='auto', backend='cpu', label=None, shift=0.0):
        from .sparse_direct import SparseDirectSolver
        if not (0.0 < float(tolerance) < 1.0):
            raise ValueError(f'nedelec_krylov: tolerance must lie in (0, 1), got {tolerance!r}')
        if int(max_iterations) < 1 or int(restart) < 2 or int(smoothing_steps) < 1 or not (0.0 < float(damping) <= 2.0):
            raise ValueError('nedelec_krylov: max_iterations >= 1, restart >= 2, smoothing_steps >= 1 and damping in '
                             f'(0, 2] needed, got {max_iterations!r}, {restart!r}, {smoothing_steps!r}, {damping!r}')
        if coarse_back_end_choice not in COARSE_BACK_ENDS:
            raise ValueError(f"nedelec_krylov: coarse_back_end must be one of {', '.join(COARSE_BACK_ENDS)}, got "
                             f'{coarse_back_end_choice!r}')
        self.tolerance = float(tolerance)
        self.max_iterations = int(max_iterations)
        self.restart = int(restart)
        self.smoothing_steps = int(smoothing_steps)
        self.damping = float(damping)
        if not (math.isfinite(float(shift)) and float(shift) >= 0.0):
            raise ValueError(f'nedelec_krylov: shift must be a finite number >= 0, got {shift!r}')
        self.shift = float(shift)
        self.backend = backend
        self.label = label if label is not None else (lambda: 'nedelec_krylov')
        # (physics name, role) of the iteration log stream (the role factory sets it; None: the label names it)
        self.iteration_owner = None
        self.flow_step = None   # step_times
        resolved = coarse_back_end(coarse_back_end_choice, backend)
        self.coarse = SparseDirectSolver(back_end=resolved, label=lambda: f'{self.label()} (coarse degree-1 factor)',
                                         backend=backend,
                                         fallback_back_end='scipy_splu' if (coarse_back_end_choice == 'auto'
                                                                            and resolved != 'scipy_splu') else None)
        self._kept = None             # coarse cuDSS / host direct factor (refactorised in place by the next prepare)
        self.last_iterations = ()     # GMRES iterations per column of the last solve_host_block
        self._counters = {'preparations': 0, 'columns': 0, 'iterations': 0, 'prepare_seconds': 0.0,
                          'solve_seconds': 0.0}

    @timed(SET_UP)
    def prepare(self, operator, row_scale, prolongation, symmetric, potential=None, shift_operator=None):
        """KrylovSolve of the free-dof operator A (host scipy CSR, complex) with the caller's row scale (n,) and the
        degree-2 <- degree-1 prolongation P (host CSR (n, n_c)) on the free dofs: coarse factor of P^T A_b P, the
        equilibrated operators (module header); potential: the gradient matrix G (host CSR (n, n_phi), the operator's
        numbering) of the hybrid smoother, None = point Jacobi only; shift_operator: X = k0^2 M of the complex shift
        A_b = A + j shift X (None or shift 0: the V-cycle on A itself)."""
        import scipy.sparse
        from .cudss_factor import is_cudss_factor
        from .host_direct import is_host_direct_factor
        started = time.perf_counter()
        operator = operator.tocsr()
        prolongation = scipy.sparse.csr_matrix(prolongation)
        if prolongation.shape[0] != operator.shape[0]:
            raise ValueError(f'nedelec_krylov: prolongation of {prolongation.shape[0]} rows for an operator of '
                             f'{operator.shape[0]}')
        scale = np.asarray(row_scale, dtype=np.float64)
        shifted = operator
        if shift_operator is not None and self.shift > 0.0:
            shift_operator = scipy.sparse.csr_matrix(shift_operator)
            if shift_operator.shape != operator.shape:
                raise ValueError(f'nedelec_krylov: shift operator {shift_operator.shape} for an operator of '
                                 f'{operator.shape}')
            shifted = (operator + (1j * self.shift) * shift_operator).tocsr()
        coarse = (prolongation.T @ shifted @ prolongation).tocsr()
        coarse.sum_duplicates()
        coarse.sort_indices()
        coarse_diagonal = np.abs(coarse.diagonal())
        if not (coarse_diagonal > 0.0).all():
            raise ValueError(f'nedelec_krylov: {int((coarse_diagonal <= 0.0).sum())} coarse unknowns have a zero '
                             'diagonal (a degree-1 dof the degree-2 operator does not reach)')
        previous, self._kept = self._kept, None
        factor = self.coarse.factorize_host(coarse, symmetric=bool(symmetric), row_scale=coarse_diagonal ** -0.5,
                                            previous=previous, symmetric_known=bool(symmetric))
        if is_cudss_factor(factor) or is_host_direct_factor(factor):
            self._kept = factor
        solve = KrylovSolve(self, operator, scale, prolongation, factor, potential, shifted)
        if residual_check.wanted(self.flow_step):
            solve.checked_matrix = residual_check.RememberedMatrix(operator)
        self._counters['preparations'] += 1
        self._counters['prepare_seconds'] += time.perf_counter() - started
        return solve

    def release(self) -> None:
        """Free the kept coarse factor (outside the cupy pool / numpy)."""
        if self._kept is not None:
            self._kept.release()
            self._kept = None

    def work_counters(self) -> dict:
        """Preparations (coarse factorisations), columns, GMRES iterations, seconds, the coarse runtime's counters
        (nested under 'coarse'); a cuDSS coarse factor's cudss_permanent_bytes also at the top level, where the solve
        flow reads the measured factor bytes of a role (model.solve_flow _CUDSS_PERMANENT_COUNTERS)."""
        counters = dict(self._counters)
        coarse = self.coarse.work_counters()
        counters['coarse'] = coarse
        if 'cudss_permanent_bytes' in coarse:
            counters['cudss_permanent_bytes'] = coarse['cudss_permanent_bytes']
        return counters


class KrylovSolve:
    """One frequency's preconditioned GMRES (module header): solve_host((n,)) / solve_host_block((n, k)) on host arrays;
    host_bytes = the coarse factor's."""

    def __init__(self, solver, operator, scale, prolongation, factor, potential=None, shifted=None):
        import scipy.sparse
        from .cudss_factor import is_cudss_factor
        self.solver = solver
        self.flow_step = solver.flow_step
        self.checked_matrix = None   # residual_check
        self.factor = factor
        self._device_coarse = solver.backend == 'gpu' and is_cudss_factor(factor)   # coarse solves stay on the device
        self.host_bytes = factor.host_bytes or solver.coarse.host_bytes
        self.scale = scale
        self.history = []   # per column of the last solve: GMRES relative residual estimate per iteration
        scaling = scipy.sparse.diags(scale)
        equilibrated = (scaling @ operator @ scaling).tocsr()
        smoother = equilibrated if shifted is None or shifted is operator else (scaling @ shifted @ scaling).tocsr()
        restriction = (scipy.sparse.diags(1.0 / scale) @ prolongation).tocsr()   # S^-1 P (module header)
        diagonal = np.abs(smoother.diagonal())
        diagonal = np.where(diagonal > 0.0, diagonal, 1.0)
        if solver.backend == 'gpu':
            import cupy
            import cupyx.scipy.sparse as device_sparse
            self.xp = cupy
            self.operator = device_sparse.csr_matrix(equilibrated.astype(np.complex128))
            self.smoother_operator = (self.operator if smoother is equilibrated
                                      else device_sparse.csr_matrix(smoother.astype(np.complex128)))
            self.prolongation = device_sparse.csr_matrix(restriction.astype(np.complex128))
            self.restriction = device_sparse.csr_matrix(restriction.T.tocsr().astype(np.complex128))
            self.inverse_diagonal = cupy.asarray(1.0 / diagonal)
        else:
            self.xp = np
            self.operator = equilibrated.astype(np.complex128)
            self.smoother_operator = self.operator if smoother is equilibrated else smoother.astype(np.complex128)
            self.prolongation = restriction.astype(np.complex128)
            self.restriction = restriction.T.tocsr().astype(np.complex128)
            self.inverse_diagonal = 1.0 / diagonal
        self.gradient = None   # S^-1 G, its transpose and A_phi's signed inverse diagonal (hybrid smoother)
        if potential is not None:
            self._prepare_potential(scipy.sparse.csr_matrix(potential), smoother, scale)

    def _prepare_potential(self, potential, equilibrated, scale):
        """S^-1 G (columns that keep a free dof), A_phi = (S^-1 G)^T A^ (S^-1 G) and its signed inverse diagonal (the
        potential direction, module header)."""
        import scipy.sparse
        if potential.shape[0] != equilibrated.shape[0]:
            raise ValueError(f'nedelec_krylov: potential space of {potential.shape[0]} rows for an operator of '
                             f'{equilibrated.shape[0]}')
        gradient = (scipy.sparse.diags(1.0 / scale) @ potential).tocsc()
        gradient = gradient[:, np.flatnonzero(np.diff(gradient.indptr) > 0)].tocsr()   # all-pinned potentials dropped
        operator_phi = (gradient.T @ equilibrated @ gradient).tocsr()
        diagonal = operator_phi.diagonal()
        keep = np.abs(diagonal) > 1e-14 * float(np.abs(diagonal).max(initial=0.0))
        if not keep.any():
            return
        gradient = gradient[:, np.flatnonzero(keep)].tocsr()
        operator_phi = operator_phi[keep][:, keep].tocsr()
        inverse_diagonal = 1.0 / diagonal[keep]
        if self.xp is not np:
            import cupyx.scipy.sparse as device_sparse
            gradient_device = device_sparse.csr_matrix(gradient.astype(np.complex128))
            transpose_device = device_sparse.csr_matrix(gradient.T.tocsr().astype(np.complex128))
            inverse_device = self.xp.asarray(inverse_diagonal)
        else:
            gradient_device = gradient.astype(np.complex128)
            transpose_device = gradient.T.tocsr().astype(np.complex128)
            inverse_device = inverse_diagonal
        self.gradient = (gradient_device, transpose_device, inverse_device)

    def _minimal_residual_step(self, direction, smoothed, current) -> None:
        """x += a d, r -= a A_b^ d in place with the residual-minimising complex a (x damping; module header: the
        V-cycle works on the shifted operator); on the gpu a stays a device scalar (no host sync; 0 where |A d| = 0)."""
        xp = self.xp
        image = self.smoother_operator @ direction
        if xp is not np:
            denominator = xp.vdot(image, image).real
            positive = denominator > 0.0
            step = xp.where(positive, self.solver.damping * xp.vdot(image, current)
                            / xp.where(positive, denominator, 1.0), 0.0)
        else:
            denominator = float(xp.vdot(image, image).real)
            if not denominator > 0.0:
                return
            step = self.solver.damping * complex(xp.vdot(image, current)) / denominator
        smoothed += step * direction
        current -= step * image

    def _potential_step(self, smoothed, current) -> None:
        """Minimal-residual step along S^-1 G D_phi^-1 (S^-1 G)^T r (nothing without a potential space)."""
        if self.gradient is None:
            return
        gradient, transpose, inverse_diagonal = self.gradient
        self._minimal_residual_step(gradient @ (inverse_diagonal * (transpose @ current)), smoothed, current)

    def _precondition(self, residual):
        """One V-cycle (module header) on the equilibrated system: every stage a minimal-residual step."""
        xp = self.xp
        smoothed = xp.zeros_like(residual)
        current = residual.copy()   # r - A^ x, kept up to date by every step
        for _ in range(self.solver.smoothing_steps):
            self._minimal_residual_step(self.inverse_diagonal * current, smoothed, current)
        self._potential_step(smoothed, current)
        coarse_residual = self.restriction @ current
        if self._device_coarse:   # cuDSS factor: solve on the device, no host round trip
            correction = self.factor.solve(coarse_residual).astype(np.complex128, copy=False)
        else:
            host_residual = coarse_residual.get() if xp is not np else coarse_residual
            correction = xp.asarray(np.asarray(self.factor.solve_host(np.ascontiguousarray(host_residual)),
                                               dtype=np.complex128))
        self._minimal_residual_step(self.prolongation @ correction, smoothed, current)
        self._potential_step(smoothed, current)
        for _ in range(self.solver.smoothing_steps):
            self._minimal_residual_step(self.inverse_diagonal * current, smoothed, current)
        return smoothed

    def _gmres(self, rhs, column):
        """(solution, iterations) of A^ y = rhs (device / host vector) by restarted flexible GMRES (the preconditioned
        directions are kept: the V-cycle's minimal-residual steps make it nonlinear); ValueError when max_iterations
        end above the tolerance."""
        xp = self.xp
        solver = self.solver
        size = rhs.shape[0]
        norm_rhs = float(xp.linalg.norm(rhs))
        solution = xp.zeros(size, dtype=np.complex128)
        if norm_rhs == 0.0:
            return solution, 0
        target = solver.tolerance * norm_rhs
        iterations = 0
        relative = 1.0
        from ..core.iteration_log import active_log
        log = active_log()
        stream = self._iteration_stream() if log is not None else None
        while iterations < solver.max_iterations:
            residual = rhs - self.operator @ solution
            beta = float(xp.linalg.norm(residual))
            relative = beta / norm_rhs
            if log is not None and iterations == 0:   # a restart's true residual would repeat its x: not logged
                log.add(stream, 0, relative)
            if beta <= target:
                return solution, iterations
            basis_size = min(solver.restart, solver.max_iterations - iterations)
            basis = xp.empty((basis_size + 1, size), dtype=np.complex128)
            directions = xp.empty((basis_size, size), dtype=np.complex128)
            hessenberg = np.zeros((basis_size + 1, basis_size), dtype=np.complex128)
            cosines = np.zeros(basis_size, dtype=np.complex128)
            sines = np.zeros(basis_size, dtype=np.complex128)
            projected = np.zeros(basis_size + 1, dtype=np.complex128)
            projected[0] = beta
            basis[0] = residual / beta
            used = 0
            for j in range(basis_size):
                directions[j] = self._precondition(basis[j])
                vector = self.operator @ directions[j]
                coefficients = basis[:j + 1].conj() @ vector            # classical Gram-Schmidt, twice
                vector -= basis[:j + 1].T @ coefficients
                again = basis[:j + 1].conj() @ vector
                vector -= basis[:j + 1].T @ again
                if xp is not np:   # one transfer of the Hessenberg column and the new norm
                    host = xp.concatenate([coefficients + again, xp.linalg.norm(vector)[None]]).get()
                    column_h, norm_v = host[:-1], float(host[-1].real)
                else:
                    column_h, norm_v = coefficients + again, float(xp.linalg.norm(vector))
                hessenberg[:j + 1, j] = column_h
                hessenberg[j + 1, j] = norm_v
                if norm_v > 0.0:
                    basis[j + 1] = vector / norm_v
                for i in range(j):   # earlier Givens rotations on the new column
                    upper = hessenberg[i, j]
                    hessenberg[i, j] = np.conj(cosines[i]) * upper + np.conj(sines[i]) * hessenberg[i + 1, j]
                    hessenberg[i + 1, j] = -sines[i] * upper + cosines[i] * hessenberg[i + 1, j]
                denominator = math.hypot(abs(hessenberg[j, j]), abs(hessenberg[j + 1, j]))
                if denominator == 0.0:   # FGMRES breakdown: A z_j adds nothing (z_j = 0 or dependent); drop column j
                    iterations += 1
                    break
                cosines[j] = hessenberg[j, j] / denominator
                sines[j] = hessenberg[j + 1, j] / denominator
                hessenberg[j, j] = denominator
                hessenberg[j + 1, j] = 0.0
                projected[j + 1] = -sines[j] * projected[j]
                projected[j] = np.conj(cosines[j]) * projected[j]
                used = j + 1
                iterations += 1
                self.history[-1].append(abs(projected[j + 1]) / norm_rhs)
                if log is not None:
                    log.add(stream, iterations, self.history[-1][-1])
                if abs(projected[j + 1]) <= target or norm_v == 0.0:
                    break
            if used == 0:   # stagnation: the preconditioned residual direction adds nothing; the check below raises
                break
            weights = np.linalg.solve(np.triu(hessenberg[:used, :used]), projected[:used])
            solution += directions[:used].T @ xp.asarray(weights)
        residual = rhs - self.operator @ solution
        relative = float(xp.linalg.norm(residual)) / norm_rhs
        if relative > solver.tolerance:
            raise ValueError(f'nedelec_krylov: column {column} did not converge: relative residual {relative:.3g} > '
                             f'{solver.tolerance:g} after {iterations} GMRES iterations (raise max_iterations or '
                             'restart, or use a sparse_direct linear solver)')
        return solution, iterations

    def _iteration_stream(self):
        """core.iteration_log stream of the GMRES solves (one solve per right-hand side column)."""
        from ..core.iteration_log import IterationStream
        solver = self.solver
        physics, role = solver.iteration_owner if solver.iteration_owner is not None else (solver.label(), 'linear')
        return IterationStream(f'{physics}/{role}', physics, 'solving the linear system A x = b (one per source)',
                               'GMRES with a two-level (p-multigrid) preconditioner',
                               'relative residual |b - A x| / |b| (GMRES estimate)', tolerance=solver.tolerance,
                               nested=True)

    def solve_host_block(self, rhs) -> np.ndarray:
        """(n, k) complex128 solutions of the (n, k) host right-hand sides (one GMRES per column; the iterations per
        column land in the solver's last_iterations)."""
        solutions = self._solve_block(rhs)
        if self.checked_matrix is not None:
            residual_check.note(self.flow_step, self.checked_matrix, np.asarray(rhs), solutions)
        return solutions

    @timed(SOLVE)
    def _solve_block(self, rhs) -> np.ndarray:
        started = time.perf_counter()
        rhs = np.asarray(rhs, dtype=np.complex128)
        single = rhs.ndim == 1
        block = rhs.reshape(rhs.shape[0], -1)
        xp = self.xp
        solutions = np.empty_like(block)
        counts = []
        self.history = []
        for column in range(block.shape[1]):
            self.history.append([])
            equilibrated = xp.asarray(self.scale * block[:, column])
            solution, count = self._gmres(equilibrated, column)
            solution = solution.get() if xp is not np else solution
            solutions[:, column] = self.scale * solution
            counts.append(int(count))
        solver = self.solver
        solver.last_iterations = tuple(counts)
        solver._counters['columns'] += len(counts)
        solver._counters['iterations'] += sum(counts)
        solver._counters['solve_seconds'] += time.perf_counter() - started
        return solutions[:, 0] if single else solutions

    def solve_host(self, rhs) -> np.ndarray:
        return self.solve_host_block(np.asarray(rhs).reshape(-1))


# ---- estimates (CPU; uncalibrated first figures) ----
def coarse_unknowns(edges, unknowns=0, shell_fraction=0.0) -> int:
    """Coarse unknowns of a mesh of `edges` edges and `unknowns` degree-2 dofs: the window's edges plus the PML shell's
    degree-2 dofs (module header "PML shell exact"), split by the shell's element fraction (an estimate; before walls
    drop theirs: an upper figure)."""
    if not 0.0 <= float(shell_fraction) <= 1.0:
        raise ValueError(f'nedelec_krylov: shell_fraction must lie in [0, 1], got {shell_fraction!r}')
    return int(round((1.0 - shell_fraction) * edges + shell_fraction * unknowns))


def coarse_yee_unknowns(edges, unknowns=0, shell_fraction=0.0) -> int:
    """coarse_unknowns counted as Yee unknowns for the 3D factor heuristics (degree-1 rows x DEGREE1_YEE_EQUIVALENT,
    degree-2 shell rows x DEGREE2_YEE_EQUIVALENT: an upper figure, the shell's factor grows like a 2D one)."""
    window = coarse_unknowns(edges, 0, shell_fraction)
    return int(DEGREE1_YEE_EQUIVALENT * window + DEGREE2_YEE_EQUIVALENT * (coarse_unknowns(edges, unknowns,
                                                                                           shell_fraction) - window))


def memory_items(values, unknowns, edges, backend, shell_fraction=0.0, *, coarse_fill, symmetric=True,
                 refactorises=True):
    """Memory items of a nedelec_krylov linear role on a degree-2 operator of `unknowns` and a mesh of `edges` edges,
    shell_fraction of its elements in a PML shell: the coarse factor (host SuperLU / host direct: coarse_fill, the
    counted entries of one triangle,
    SuperLU in its own order; a host item; cuDSS: direct_estimates.factor_device_bytes on the coarse rows, outside
    the cupy pool), the coarse operator, the equilibrated operator and prolongation copies, the GMRES basis and
    directions (2 restart + 1 vectors), smoother vectors; the backend's arrays on the gpu are run items.
    Returns a dict of MemoryEstimate.from_items keywords {'host_items', 'run_items', 'transient_items',
    'external_items', 'external_extra'}: a cuDSS coarse factor is an external item (COARSE_FACTOR_ITEM; LDL^T when
    symmetric, as prepare's symmetric_known factorisation) with its plan's pool items (operator copies, rhs buffer and
    row scale; index maps when it refactorises, i.e. more than one frequency on the kept plan: the fused route when
    symmetric), labelled from COARSE_FACTOR_ITEM (kept with the factor), and transients (one coarse solve:
    CUDSS_SOLVE_PHASE; a refresh: CUDSS_REFACTOR_PHASE; not kept)."""
    from ..core.memory_estimate import COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES, superlu_host_bytes
    from . import direct_estimates as de
    from .sparse_direct import CUDSS_BACK_ENDS, MIXED_BACK_ENDS
    coarse = coarse_unknowns(edges, unknowns, shell_fraction)
    restart = int(values.get('restart', 60))
    vector_bytes = COMPLEX128_BYTES * int(unknowns)
    operator_bytes = 45 * COMPLEX128_CSR_ENTRY_BYTES * int(unknowns)          # degree-2 rows (~45 entries)
    prolongation_bytes = 2 * 7 * COMPLEX128_CSR_ENTRY_BYTES * int(unknowns)    # P and P^T (~7 entries per fine row)
    krylov = ((f'{GMRES_BASIS_ITEM} ({2 * restart + 1} complex128 vectors)', (2 * restart + 1) * vector_bytes),
              ('equilibrated operator (+ its shifted twin of the V-cycle), prolongation / restriction copies',
               operator_bytes * (2 if float(values.get('shift', 0.0)) > 0.0 else 1) + prolongation_bytes),
              (SMOOTHER_VECTORS_ITEM, 4 * vector_bytes),
              # hybrid smoother: S^-1 G and its transpose (~4 entries per degree-2 row), A_phi on the P2 Lagrange dofs
              # (~1 / 3 of the Nedelec unknowns, ~27 entries per row)
              ('hybrid smoother potential space (S^-1 G, transpose, A_phi)',
               2 * 4 * COMPLEX128_CSR_ENTRY_BYTES * int(unknowns) + 9 * COMPLEX128_CSR_ENTRY_BYTES * int(unknowns)))
    coarse_choice = coarse_back_end(values.get('coarse_back_end', 'auto'), backend)
    coarse_entries = DEGREE1_ROW_ENTRIES * coarse
    own_order = de.MINIMUM_DEGREE_FILL_3D if coarse_choice == 'scipy_splu' else 1.0
    factor_bytes = superlu_host_bytes(own_order * coarse_fill, coarse, coarse_entries)
    coarse_item = ((f'{COARSE_FACTOR_ITEM} ({coarse_choice}, {coarse:,} unknowns: window degree 1, PML shell degree '
                    '2; counted fill)', factor_bytes),)
    coarse_matrix = (('coarse operator P^T A P', coarse_entries * COMPLEX128_CSR_ENTRY_BYTES),)
    on_device = backend == 'gpu' and coarse_choice in CUDSS_BACK_ENDS
    pieces = {'host_items': coarse_matrix, 'run_items': (), 'transient_items': (), 'external_items': (),
              'external_extra': 0}
    if not on_device:
        pieces['host_items'] += coarse_item
        if backend == 'gpu':
            pieces['run_items'] = krylov
        else:
            pieces['host_items'] += krylov
        return pieces
    # SparseDirectSolver.factorize_host on cuDSS (prepare: symmetric_known=symmetric, previous= the kept factor)
    mixed = coarse_choice in MIXED_BACK_ENDS
    symmetric = bool(symmetric)
    permanent, extra = de.factor_device_bytes(coarse, coarse_entries, COMPLEX128_BYTES, 3, mixed, symmetric=symmetric)
    kind = 'LDL^T' if symmetric else 'LU'
    run = [(f'{COARSE_FACTOR_ITEM}: cuDSS operator copies, rhs buffer and row scale',
            de.operator_copy_bytes(coarse, coarse_entries, COMPLEX128_BYTES, symmetric, mixed)
            + de.solve_buffer_bytes(coarse, COMPLEX128_BYTES, mixed))]
    transient = [(de.CUDSS_SOLVE_PHASE, 'coarse cuDSS solve vectors (one coarse solve of a V-cycle)',
                  de.solve_peak_bytes(coarse, COMPLEX128_BYTES, mixed))]
    if refactorises:
        if symmetric:
            maps = de.fused_index_map_bytes(coarse, coarse_entries)
            peak = de.fused_refresh_peak_bytes(coarse_entries, coarse, COMPLEX128_BYTES, mixed)
        else:
            maps = de.index_map_bytes(coarse, coarse_entries, symmetric=False)
            peak = de.refresh_peak_bytes(coarse_entries, COMPLEX128_BYTES, n_unknowns=coarse, mixed=mixed)
        run.append((f'{COARSE_FACTOR_ITEM}: cuDSS index maps of the refactorisations', maps))
        transient.append((de.CUDSS_REFACTOR_PHASE, 'coarse cuDSS refactorisation on the planned pattern (refresh '
                                                   'peak)', peak))
    pieces.update(run_items=krylov + tuple(run), transient_items=tuple(transient),
                  external_items=((f"{COARSE_FACTOR_ITEM} ({coarse_choice} {kind}, {'mixed' if mixed else 'double'}, "
                                   f'{coarse:,} unknowns: window degree 1, PML shell degree 2)', permanent),),
                  external_extra=extra)
    return pieces


def time_estimate(values, work):
    """Run-time recipe of a nedelec_krylov role (core.time_estimate.SolverWork of the degree-2 operator): per
    factorization the coarse factor (the sparse_direct recipe at COARSE_YEE_FRACTION of the unknowns), per solve
    ITERATIONS_GUESS GMRES iterations (2 smoothing passes x smoothing_steps + 2 Spmv of the operator, two potential
    sweeps of 2 more operator-sized products each, one coarse solve, restart / 2 x 2 Gram-Schmidt vector passes on
    average)."""
    from dataclasses import replace

    from ..core import time_estimate as te
    from .direct_estimates import time_estimate as direct_time_estimate
    coarse_size = max(COARSE_YEE_FRACTION * float(work.unknowns), 1.0)
    coarse_work = replace(work, unknowns=coarse_size, nnz=DEGREE1_ROW_ENTRIES * coarse_size,
                          solves=float(work.solves) * ITERATIONS_GUESS, solves_kind='guess', rhs=1.0)
    coarse = direct_time_estimate({'back_end': coarse_back_end(values.get('coarse_back_end', 'auto'), work.backend)},
                                  coarse_work)
    steps = int(values.get('smoothing_steps', 2))
    restart = int(values.get('restart', 60))
    unknowns = float(work.unknowns)
    spmv = te.Spmv(unknowns, float(work.nnz), 16)
    orthogonal = te.Elementwise(16.0 * unknowns * restart, 16.0 * unknowns * restart / 2.0, launches=4)
    iteration = te.TimeItem(ITERATIONS_ITEM, 'iteration',
                            float(work.solves) * ITERATIONS_GUESS, 'guess',
                            tuple((1.0, spmv) for _ in range(2 * steps + 6)) + ((1.0, orthogonal),),
                            limit=float(work.solves) * int(values.get('max_iterations', 2000)), per_step=work.per_step)
    return te.combine((coarse, te.TimeEstimate((iteration,))))
