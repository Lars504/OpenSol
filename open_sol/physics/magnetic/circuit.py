"""Solid-conductor circuit rows and the host solve of the time-harmonic magnetic system (host numpy / scipy; tensor and
triangle meshes): per conductor k an applied field v_k (planar V/m, axisymmetric V / (2 pi)) with J = sigma (v_k / r -
j omega A) on its cells; a current drive adds one bordered row (scaled by 1 / (j omega): the system stays complex
symmetric, but for a moving piece's row), a voltage drive moves v_k to the rhs. RecycledFactor
keeps the factor of the 'linear' sparse_direct runtime and its recycled-factor GMRES re-solves."""
import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import array_module_of
from ...solvers.direct_estimates import SPLU_LIMIT_UNKNOWNS, SPLU_WARN_UNKNOWNS
from ...solvers.host_direct import host_library_remedy
from ...solvers.pcg import kept_factor_krylov
from ...solvers.sparse_direct import RECYCLE_MAX_ITERATIONS

CONDUCTORS = ('stranded', 'solid')   # coil kinds of magnetic_fields_ac
DRIVES = ('current', 'voltage')       # solid-conductor drives (stranded coils are always current-driven)
CIRCUIT_DRIVE = 'circuit'             # coil drive of an external circuit (triangle meshes: MagneticACFEMPhysics)
# Per-coil results (table columns after 'feature', scalars <coil>_<key>) of magnetic_fields_ac.
COIL_RESULT_KEYS = ('current_re', 'current_im', 'voltage_re', 'voltage_im', 'resistance', 'inductance', 'power')
_SMALLER_TRIANGLE_MODEL = 'coarsen the mesh away from the conductors, use linear elements or shrink the domain'


@dataclass(frozen=True, eq=False)
class ConductorRow:
    """One solid conductor on the free unknowns: positions (free index), weights g = int sigma phi / r there (tensor:
    sigma A / r per cell) [c], drive 'current' (value = I [A]) or 'voltage' (value = v_k), both complex; conductance G
    = int sigma / r dA (tensor: sum of the weights) and row_offset g . u of the fixed unknowns (border rhs).
    row_weights: the row's own weights where the net current holds more than -j omega g . u (the v x B current of a
    moving piece, whose matrix is not symmetric anyway); None: weights."""
    name: str
    positions: np.ndarray
    weights: np.ndarray
    drive: str
    value: complex
    conductance: float
    row_offset: complex = 0.0
    row_weights: np.ndarray | None = None


def bordered_system(matrix, rhs, conductors, omega):
    """(matrix, rhs) with one row / column per current-driven conductor appended (in conductor order): column
    -weights, row -weights, diagonal G / (j omega), rhs I / (j omega) + row_offset; voltage drives add weights v_k to the
    rhs of their unknowns."""
    import scipy.sparse
    rhs = np.array(rhs, dtype=np.complex128)
    driven = [conductor for conductor in conductors if conductor.drive == 'current']
    for conductor in conductors:
        if conductor.drive == 'voltage':
            rhs[conductor.positions] += conductor.weights * conductor.value
    if not driven:
        return matrix, rhs
    n_free = matrix.shape[0]
    rows, columns, values = [], [], []
    border_rhs = np.empty(len(driven), dtype=np.complex128)
    for k, conductor in enumerate(driven):
        border_index = n_free + k
        rows += [conductor.positions, np.full(conductor.positions.size, border_index), [border_index]]
        columns += [np.full(conductor.positions.size, border_index), conductor.positions, [border_index]]
        row = conductor.weights if conductor.row_weights is None else conductor.row_weights
        values += [-conductor.weights, -row, [conductor.conductance / (1j * omega)]]
        border_rhs[k] = conductor.value / (1j * omega) + conductor.row_offset
    size = n_free + len(driven)
    border = scipy.sparse.csr_matrix(
        (np.concatenate(values).astype(np.complex128), (np.concatenate(rows), np.concatenate(columns))),
        shape=(size, size))
    padded = scipy.sparse.bmat([[matrix, None], [None, scipy.sparse.csr_matrix((len(driven), len(driven)))]],
                               format='csr')
    return (padded + border).tocsr(), np.concatenate((rhs, border_rhs))


def coil_result_values(current, voltage, omega, conductor, drive) -> dict:
    """COIL_RESULT_KEYS of a complex current and loop voltage: Z = V / I -> resistance Re Z, inductance Im Z / omega,
    power Re(V I*) / 2, plus conductor and drive."""
    impedance = voltage / current if current != 0 else complex(math.nan, math.nan)
    return {'current_re': current.real, 'current_im': current.imag, 'voltage_re': voltage.real,
            'voltage_im': voltage.imag, 'resistance': impedance.real, 'inductance': impedance.imag / omega,
            'power': 0.5 * (voltage * np.conj(current)).real, 'conductor': conductor, 'drive': drive}


def coil_drive(name, conductor, drive, current, voltage, phase, turns, fill_factor, allow_circuit=False) -> tuple:
    """(drive, complex value) of an AC coil after the shared checks (ValueError): a stranded coil is current-driven
    unless an external circuit drives it; value = current (or a solid conductor's voltage) x e^(j phase deg), 0 for
    drive CIRCUIT_DRIVE (the circuit solves the current; only MagneticACFEMPhysics passes allow_circuit)."""
    drives = DRIVES + ((CIRCUIT_DRIVE,) if allow_circuit else ())
    if conductor not in CONDUCTORS or drive not in drives:
        raise ValueError(f"coil '{name}': conductor must be one of {CONDUCTORS} and drive one of {drives}, got "
                         f'{conductor!r}, {drive!r}')
    if int(turns) < 1 or not 0.0 < float(fill_factor) <= 1.0:
        raise ValueError(f"coil '{name}': need turns >= 1 and 0 < fill_factor <= 1, got {turns}, {fill_factor}")
    if drive == CIRCUIT_DRIVE:
        return drive, 0j
    drive = 'current' if conductor == 'stranded' else drive
    rotation = complex(np.exp(1j * math.radians(float(phase))))
    return drive, (float(current) if drive == 'current' else float(voltage)) * rotation


def stranded_resistance(turns, fill_factor, area, path, sigma) -> float:
    """R_dc = turns^2 / (fill_factor area^2) sum(path / sigma) over the coil's conducting cells / elements (path: area x
    loop length per cell; sigma 0 cells skipped, a negative sigma kept: an overridden gain)."""
    return (turns ** 2 / (fill_factor * area ** 2)
            * float(np.sum(np.where(sigma != 0.0, path / np.where(sigma != 0.0, sigma, 1.0), 0.0))))


def add_to_cells(out, cells, density) -> None:
    """out[cells] += density (host (k,) W/m^3; cells: an index array, or one per axis, each cell once) on the backend of
    out: the winding loss a heat coupling adds to its buffer."""
    xp = array_module_of(out)
    cells = tuple(xp.asarray(index) for index in (cells if isinstance(cells, tuple) else (cells,)))
    out[cells] += xp.asarray(density, dtype=out.dtype)


def triangle_size_issue(n_unknowns, order):
    """(level, text) of the complex FEM system of n_unknowns (dofs + circuit rows, Lagrange order) on host
    SuperLU near ('warning') or over ('error') its limits, else None. CPU only; other back ends skip it
    (direct_estimates.SELF_GUARDED_BACK_ENDS)."""
    text = f'{int(n_unknowns):,} complex unknowns (P{order} vector potential dofs and circuit rows)'
    if n_unknowns > SPLU_LIMIT_UNKNOWNS:
        return 'error', (f'{text} exceed the {SPLU_LIMIT_UNKNOWNS:,} limit of the host SuperLU solver: its L + U '
                         f'factors would fill the host memory; {_SMALLER_TRIANGLE_MODEL}, or take '
                         f'{host_library_remedy()}')
    if n_unknowns > SPLU_WARN_UNKNOWNS:
        return 'warning', (f'{text} exceed ~{SPLU_WARN_UNKNOWNS:,}, the practical size of host SuperLU; '
                           f'{_SMALLER_TRIANGLE_MODEL}, or take {host_library_remedy()}')
    return None


# Real kept-factor reuse under a Newton loop (RecycledFactor reuse_tolerance = newton_reuse_tolerance): the inner
# error target is KEPT_FACTOR_NEWTON_FRACTION x the Newton tolerance (relative change of the state), so a re-solved
# update moves the converged state by at most 1 % of that tolerance; never below KEPT_FACTOR_TOLERANCE_FLOOR (the
# float64 floor of the estimate ||M^-1 r||), and off (every tangent factorised) when that floor would exceed 0.1 x the
# Newton tolerance
KEPT_FACTOR_NEWTON_FRACTION = 0.01
KEPT_FACTOR_TOLERANCE_FLOOR = 1e-13
# Estimators of that reuse (uncalibrated guesses): a Newton step refactorises about once (its first tangent, after the
# step's jump of dt / history; later ones re-solve), a re-solve takes this many CG iterations, each one
# back-substitution and one CSR product, plus 2 of each (start, true-residual check); CG keeps this many float64
# vectors of n (solution, residual, correction, direction, product, the scaled start), GMRES its cycle's
# RECYCLE_MAX_ITERATIONS + 4
KEPT_FACTOR_REFACTORIZATIONS_GUESS = 1.0
KEPT_FACTOR_CG_ITERATIONS_GUESS = 6
KEPT_FACTOR_CG_VECTORS = 6
# After a failed real re-solve the next 1, 2, 4, ... (at most this many) new tangents are factorised without trying
# (a steep law changes its early tangents too much for the kept factor: each failure costs ~8 CG iterations); a
# successful re-solve resets the back-off
KEPT_FACTOR_BACKOFF_MAX = 8
# Krylov iterations a re-solve is expected to take (the estimators' CG guess + its start and true-residual check): every
# solve of one operator revision draws on one shared budget of RECYCLE_MAX_ITERATIONS (about what a factorisation is
# worth), so a revision with more than RECYCLE_MAX_ITERATIONS // this many solves (Schur columns of several
# conductors, circuit port responses) would exhaust it and factorise after wasted Krylov work: it factorises up front
KEPT_FACTOR_RESOLVE_ITERATIONS = KEPT_FACTOR_CG_ITERATIONS_GUESS + 2


def kept_factor_pays(solves_per_revision) -> bool:
    """True when the real kept-factor reuse of a revision with this many solves fits the shared budget
    (solves x KEPT_FACTOR_RESOLVE_ITERATIONS <= RECYCLE_MAX_ITERATIONS); else RecycledFactor factorises it up front."""
    return float(solves_per_revision) * KEPT_FACTOR_RESOLVE_ITERATIONS <= RECYCLE_MAX_ITERATIONS


def newton_reuse_tolerance(nonlinear_tolerance):
    """RecycledFactor(real=True) reuse_tolerance of a Newton loop converged on a relative change <= nonlinear_tolerance
    (module rule above): KEPT_FACTOR_NEWTON_FRACTION x it, at least KEPT_FACTOR_TOLERANCE_FLOOR; None (no reuse) when
    that floor exceeds 0.1 x nonlinear_tolerance."""
    tolerance = float(nonlinear_tolerance)
    target = max(KEPT_FACTOR_NEWTON_FRACTION * tolerance, KEPT_FACTOR_TOLERANCE_FLOOR)
    return target if target <= 0.1 * tolerance else None


def kept_factor_newton_work(iterations, solves_per_iteration=1.0) -> dict:
    """Estimator work of a Newton step of `iterations` tangents on a reusing RecycledFactor (a recyclable host factor;
    cuDSS refactorises every tangent): {'factorizations': KEPT_FACTOR_REFACTORIZATIONS_GUESS (at most iterations),
    'solves': direct solves of the factorised tangents + KEPT_FACTOR_RESOLVE_ITERATIONS back-substitutions per
    re-solve, 'products': as many CSR products of the re-solves} (solves_per_iteration: solves per tangent, e.g. 1 +
    the Schur columns). A tangent whose solves do not fit the shared budget (kept_factor_pays False) is factorised
    every iteration, as RecycledFactor does: no re-solve work."""
    iterations = float(iterations)
    if not kept_factor_pays(solves_per_iteration):
        return {'factorizations': iterations, 'solves': iterations * float(solves_per_iteration), 'products': 0.0}
    factorizations = min(iterations, KEPT_FACTOR_REFACTORIZATIONS_GUESS)
    resolves = (iterations - factorizations) * float(solves_per_iteration)
    per_resolve = float(KEPT_FACTOR_RESOLVE_ITERATIONS)
    return {'factorizations': factorizations,
            'solves': factorizations * float(solves_per_iteration) + per_resolve * resolves,
            'products': per_resolve * resolves}


def kept_factor_krylov_item(n_unknowns, positive_definite=True) -> tuple:
    """(label, host bytes) of the real reuse's Krylov vectors: KEPT_FACTOR_CG_VECTORS float64 vectors of n_unknowns
    (CG), RECYCLE_MAX_ITERATIONS + 4 for GMRES."""
    if positive_definite:
        return (f'kept-factor CG vectors ({KEPT_FACTOR_CG_VECTORS} x float64, host)',
                KEPT_FACTOR_CG_VECTORS * 8.0 * float(n_unknowns))
    return (f'kept-factor GMRES basis ({RECYCLE_MAX_ITERATIONS + 4} x float64, host)',
            (RECYCLE_MAX_ITERATIONS + 4) * 8.0 * float(n_unknowns))


class RecycledFactor:
    """The factorisation of a bordered host system through a 'linear' sparse_direct runtime and its reuse: direct
    solves while the operator revision matches, after a change a Krylov solve preconditioned by the old factor
    (recyclable SuperLU / MUMPS / PARDISO factors of the same size; a cuDSS factor is not: it is refactorised on its
    plan), else refactorised. An operator that stays (BDF2 at fixed dt) is refactorised once its solves took
    RECYCLE_MAX_ITERATIONS in all. Complex: GMRES (complex128) to the true residual RECYCLE_RTOL, always on. real: a
    real symmetric system (factorize_host(real=True); float64 solutions for a real rhs) refactorises on every change
    unless the caller opts in with reuse_tolerance: then solvers.pcg.kept_factor_krylov in float64 (CG when
    positive_definite, else GMRES) accepts a re-solve whose error estimate ||M^-1 r||_2 is <= reuse_tolerance x
    max(reference, ||x||_2) (solve's reference; Newton callers take newton_reuse_tolerance), each re-solve capped at
    what is left of the revision's shared RECYCLE_MAX_ITERATIONS, with the same fallback (a fresh factorisation when it
    fails, stalls or breaks down), and after a failure skips the re-solve for the next 1, 2, 4, ... new revisions
    (KEPT_FACTOR_BACKOFF_MAX; reset by a success); a new revision is factorised up front when the last revision's
    solves (Schur columns, circuit ports: counted here, no caller hint) would not fit that budget (kept_factor_pays:
    skipped_revisions counts them); a complex rhs always refactorises.
    Both count on the runtime (count_recycled: recycled_solves, gmres_iterations = every Krylov iteration).
    symmetric False: a general (LU) factor, e.g. an operator with a motion term (the owner may switch it between
    builds; the next factorisation follows)."""

    def __init__(self, host_solver, real=False, symmetric=True, reuse_tolerance=None, positive_definite=False):
        self.host_solver = host_solver
        self.real = bool(real)
        self.symmetric = bool(symmetric)
        if reuse_tolerance is not None and not (self.real and 0.0 < float(reuse_tolerance) < 1.0):
            raise ValueError('RecycledFactor: reuse_tolerance is the opt-in of a real factor (complex ones always '
                             f'recycle at RECYCLE_RTOL) and must be in (0, 1), got {reuse_tolerance!r} '
                             f'(real={self.real})')
        if positive_definite and not self.symmetric:
            raise ValueError('RecycledFactor: positive_definite needs a symmetric system')
        self.reuse_tolerance = None if reuse_tolerance is None else float(reuse_tolerance)
        self.positive_definite = bool(positive_definite)   # the real reuse runs CG (matrix and old factor SPD)
        self.factorization = None
        self.revision = None          # operator revision the factorisation belongs to
        self.last_solution = None     # Krylov start of the next recycled solve
        self.recycled_revision = None   # operator revision of the latest recycled solves
        self.recycled_iterations = 0    # Krylov iterations they took in all
        self.factor_bytes = None      # host L + U of the last factorisation (0: a device factor)
        self.backoff = 0              # real reuse: new revisions factorised outright after the last failure
        self.backoff_left = 0         # of those, still to come (KEPT_FACTOR_BACKOFF_MAX)
        self.solve_revision = None    # revision the solve count below belongs to
        self.revision_solves = 0      # solves of it so far
        self.expected_solves = 1      # solves of the revision before it (the next revision's expected count)
        self.skipped_revisions = 0    # real reuse: revisions factorised up front (kept_factor_pays False)

    def solve(self, matrix, rhs, revision, reference=0.0) -> np.ndarray:
        """Host solution of matrix x = rhs (matrix: the operator of `revision`; complex unless real with a real rhs).
        reference (the real reuse only): the scale its error target is relative to when larger than ||x||_2, e.g. the
        state norm (max |state| for a max-norm test) when x is a Newton increment."""
        if revision != self.solve_revision:
            if self.solve_revision is not None:
                self.expected_solves = self.revision_solves
            self.solve_revision, self.revision_solves = revision, 0
        self.revision_solves += 1
        factorization = self.factorization
        solution = None
        if factorization is not None and self.revision == revision:
            solution = factorization.solve_host(rhs)
        elif (factorization is not None and getattr(factorization, 'recyclable', False)
              and factorization.n_unknowns == rhs.size
              and (not self.real or (self.reuse_tolerance is not None and np.asarray(rhs).dtype.kind != 'c'))):
            if self.recycled_revision != revision:
                self.recycled_revision, self.recycled_iterations = revision, 0
                if self.real and self.backoff_left > 0:   # backing off after a failed re-solve: factorise
                    self.backoff_left -= 1
                    self.recycled_iterations = RECYCLE_MAX_ITERATIONS
                elif self.real and not kept_factor_pays(self.expected_solves):   # its solves would exhaust the budget
                    self.skipped_revisions += 1
                    self.recycled_iterations = RECYCLE_MAX_ITERATIONS
            if self.recycled_iterations < RECYCLE_MAX_ITERATIONS:
                start = (self.last_solution if self.last_solution is not None and self.last_solution.size == rhs.size
                         else None)
                if self.real:   # capped at the revision's remaining share of the budget
                    solution, iterations = kept_factor_krylov(
                        factorization.solve_host, matrix, rhs, self.reuse_tolerance,
                        RECYCLE_MAX_ITERATIONS - self.recycled_iterations,
                        initial=None if start is None or start.dtype.kind == 'c' else start, reference=reference,
                        positive_definite=self.positive_definite)
                    self.host_solver.count_recycled(iterations, solution is not None)
                    self.backoff = 0 if solution is not None else min(max(2 * self.backoff, 1),
                                                                      KEPT_FACTOR_BACKOFF_MAX)
                    self.backoff_left = self.backoff
                else:
                    solution, iterations = self.host_solver.solve_recycled_host(factorization, matrix, rhs, start)
                self.recycled_iterations += iterations
        if solution is None:
            self.factorize(matrix, revision)
            solution = self.factorization.solve_host(rhs)
        self.last_solution = solution
        return solution

    def solve_block(self, matrix, block, revision) -> np.ndarray:
        """Host solutions (n, k) of matrix X = block on the factor of `revision` (factorised when it is not held: so
        many solves do not pay a kept factor), in one library call."""
        if revision != self.solve_revision:
            if self.solve_revision is not None:
                self.expected_solves = self.revision_solves
            self.solve_revision, self.revision_solves = revision, 0
        self.revision_solves += block.shape[1]
        if self.factorization is None or self.revision != revision:
            self.factorize(matrix, revision)
        return np.asarray(self.factorization.solve_host_block(block))

    def factorize(self, matrix, revision) -> None:
        """Factorise the operator of `revision`: a cuDSS factor (has release) is refreshed on its plan (previous=); a
        symmetric system (complex symmetric or real): LDL^T, else LU."""
        factorization = self.factorization
        device_factor = factorization if getattr(factorization, 'release', None) is not None else None
        self.factorization = self.host_solver.factorize_host(matrix, real=self.real, symmetric=self.symmetric,
                                                             previous=device_factor)
        if device_factor is not None and self.factorization is not device_factor:
            device_factor.release()   # replaced (new options or a SuperLU fallback); release is idempotent
        self.revision = revision
        self.factor_bytes = self.factorization.host_bytes or 0

    def drop(self) -> None:
        """Free the factorisation (another one takes over); the next solve factorises anew."""
        release = getattr(self.factorization, 'release', None)
        if release is not None:
            release()
        self.factorization = self.revision = self.last_solution = self.recycled_revision = None
        self.backoff = self.backoff_left = 0
        self.solve_revision, self.revision_solves, self.expected_solves = None, 0, 1


def tune_circuit(solver, prepare) -> None:
    """Find the due values of the TUNED_AT capacitors in a harmonic solver's external circuit (core.circuit: tuned
    capacitors) before its solve: prepare() -> host builds the operator of the present frequency. At the solve's own
    frequency the circuit needs the same port responses, so the value costs nothing; at another one the operator is
    built and factorised once more, and the value then holds for every solve frequency until a material changes
    (forget_tuning). Afterwards the solver is back at its frequency, its operator dirty when another one was built."""
    circuit = solver.circuit
    frequencies = () if circuit is None else circuit.tuning_frequencies
    if not frequencies:
        return
    present = solver.frequency
    try:
        for frequency in sorted(frequencies, key=lambda value: value == present):   # its own last: reused by the solve
            solver.set_frequency(frequency)
            circuit.tune(solver, prepare())
    finally:
        solver.set_frequency(present)
