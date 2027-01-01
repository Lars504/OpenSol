"""When an Arnoldi search of a shift-invert map may stop: a judge for ArpackShiftInvertSolver.eigs_host (judge=) that
brings to full accuracy only the eigenpairs that can enter the caller's answer, and a second search beside the found
ones for what a single start vector cannot show (search_answer runs both). numpy only at module level."""
# A mode search asks for the k eigenvalues nearest the shift and keeps the n highest-ranked ones that are no PML modes.
# ARPACK's test brings all k to the tolerance; the PML modes among them are a crowded, non-normal cluster that needs
# hundreds to thousands of applications although every one is thrown away. PairJudge sees the whole projected problem at
# every restart and stops when these hold for the k largest |theta| (Ritz pairs i, residual norm r_i = |b y_i| of the
# Krylov relation, exact to round-off because the basis is orthonormal; condition number c_i in the projected problem):
# 1. Accuracy: every pair of the answer has r_i <= tolerance |theta_i|, the test all k had to pass before: its value AND
#    its vector are what the full search gives. Nothing is inferred from a small eigenvalue change (on a non-normal map
#    that says little about the vector).
# 2. Rank: a pair that is not at the tolerance is left out only if its rank value lies below the last one of the answer
#    by more than its error, VALUE_SAFETY x the first-order bound c_i r_i (+ rank_gap |value|: a pair cut in two is
#    reported). With fewer than n pairs in the answer nothing is left out by rank.
# 3. Kind: a pair is thrown away as "outside" (PML share above share_limit) on its own vector only if the share is
#    further from the limit than that vector can be wrong (r_i over the gaps to the other Ritz values).
# 4. The rest are vectors too poor to be judged one by one (neighbours in the cluster, mixed with each other). A mode
#    hidden among them is, to the accuracy r_i / |theta_i| <= SPAN_RESIDUAL asked here, a combination of them: they are
#    thrown away together only if NO combination has a share at or below the limit (smallest eigenvalue of the share
#    matrix on their span). Else the search goes on: it costs applications, never a mode.
# 5. The k nearest: which pairs are among them is known to the largest value error (rule 2) of the k. That decides
#    nothing while the answer has room (a mode just outside is one more mode), but a pair that close to the smallest
#    |theta| of the k may not push another one out of the answer: the search goes on until it stands clear of the edge.
# At worst every pair reaches the tolerance, the end of the full search. What no single Krylov space shows is a second
# eigenvector of the same eigenvalue (symmetric or equal separate guides): in exact arithmetic it never appears, a long
# search finds it through round-off. search_beside therefore searches again from an independent start, orthogonal to the
# pairs found (PartnerJudge: until every Ritz value is told apart from the eigenvalues of the answer or is a partner at
# the tolerance), and repeats it until nothing is added. The same holds for a start without a component along a mode (an
# earlier mode of a mirror-symmetric guide lacks every mode of the other parity): search_answer gives every start a
# random share. The second search does not judge by shares: a vector of the deflated map is the eigenvector less its
# part along the found ones, so a partner is completed first, then judged.
import itertools
from typing import NamedTuple

import numpy as np

from .arpack_shift_invert import SCIPY_DEFAULT_BASIS, arnoldi_basis_size, device_arnoldi_fits, guarded_start_vector
from .step_times import SEARCH, span

VALUE_SAFETY = 2.0      # x the first-order error bound of a Ritz value (rule 2, search_beside)
VECTOR_SAFETY = 2.0     # share error per vector error (rule 3): |d share| <= 2 |d x| for unit vectors
SPAN_RESIDUAL = 2e-2    # largest r / |theta| of the pairs judged by their span (rule 4)
# floor of the tolerance: r of a converged pair stays at a few eps |theta| (rounding of the restarts), so eps is not met
JUDGE_TOLERANCE_FLOOR = 1e-14
MAX_SEARCHES = 8        # searches beside the found pairs before the caller is told
# estimators: applications of a judged search and the ones beside it per vector of the first search's basis (guides with
# PML, n_modes 1 to 12: median 2 on Yee cells, 3 on triangles, range 1 to 7, the most where few guided modes exist)
JUDGED_APPLICATIONS_PER_BASIS = 3.0
BESIDE_BASIS_PER_WANTED = 3   # Arnoldi basis per pair of a search beside: it needs no accurate pair, a short one stops
                              # soonest (2 / 3 / 4 / 5 / 8: 402 / 390 / 390 / 414 / 456 applications)


class _RitzPairs:
    """The n_wanted largest |theta| of a projected problem (Schur form, residual row): theta, residual r, relative (r /
    |theta|), condition, coefficients of the unit Ritz vectors on the basis, values (every Ritz value), order (the
    pairs in it)."""

    def __init__(self, schur, residual_row, n_wanted):
        self.values, right = np.linalg.eig(schur)   # unit columns
        self.order = np.argsort(-np.abs(self.values), kind='stable')[:n_wanted]
        self.all_conditions = np.linalg.norm(np.linalg.inv(right), axis=1)
        self.condition = self.all_conditions[self.order]
        self.theta = self.values[self.order]
        self.residual = np.abs(residual_row @ right)[self.order]
        magnitude = np.abs(self.theta)
        self.relative = self.residual / np.where(magnitude > 0.0, magnitude, 1.0)
        self.coefficients = right[:, self.order]


def _shares(grams) -> np.ndarray:
    outside, total = grams
    return np.real(np.diag(outside)) / np.maximum(np.real(np.diag(total)), 1e-300)


class PairJudge:
    """judge(schur, residual_row, vectors_of) -> stop, called at every restart (rules 1 to 5 of the module header).
    value_of(theta) -> real rank values (higher first); value_slope(theta) -> |d value / d theta|; n_answer: pairs of the
    answer; share_grams(vectors (n, k)) -> (k, k) Hermitian (outside, total): the shares by which pairs are thrown away;
    n_required: stop (`short`) as soon as fewer Ritz pairs than this can be of the answer (a narrow search the caller
    widens; 0: never). Afterwards: theta, vectors, share, relative, condition, answer (bool: at the tolerance and not
    outside)."""

    def __init__(self, n_wanted, n_answer, tolerance, value_of, value_slope, share_grams, share_limit=0.5,
                 rank_gap=0.0, n_required=0):
        self.n_wanted, self.n_answer = int(n_wanted), int(n_answer)
        self.tolerance = max(float(tolerance), JUDGE_TOLERANCE_FLOOR)
        self.value_of, self.value_slope, self.share_grams = value_of, value_slope, share_grams
        self.share_limit, self.rank_gap, self.n_required = float(share_limit), float(rank_gap), int(n_required)
        self.theta = self.vectors = self.share = self.answer = self.relative = self.condition = None
        self.short = False

    def last_value(self, rank_values):
        """Rank value from which a pair enters the answer of pairs with these rank values, None while it has room."""
        if rank_values.size < self.n_answer:
            return None
        last = np.sort(rank_values)[-self.n_answer]
        return last - self.rank_gap * abs(last)

    def __call__(self, schur, residual_row, vectors_of) -> bool:
        pairs = _RitzPairs(schur, residual_row, self.n_wanted)
        vectors = vectors_of(pairs.coefficients)
        at_tolerance = pairs.relative <= self.tolerance
        outside, total = self.share_grams(vectors)
        share = _shares((outside, total))
        inside = share <= self.share_limit
        self.theta, self.vectors, self.share = pairs.theta, vectors, share
        self.relative, self.condition = pairs.relative, pairs.condition
        self.answer = at_tolerance & inside
        self.short = np.count_nonzero(inside) < self.n_required
        if self.short:
            return True
        error = np.where(at_tolerance, 0.0, VALUE_SAFETY * pairs.condition * pairs.residual)
        rank_values = self.value_of(pairs.theta)
        if self._cut_at_edge(np.abs(pairs.theta), rank_values, inside, np.max(error)):
            return False
        gaps = np.abs(pairs.theta[:, None] - pairs.values[None, :])
        gaps[np.arange(pairs.theta.size), pairs.order] = np.inf
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            vector_error = pairs.residual * np.sqrt(np.sum((pairs.all_conditions / gaps) ** 2, axis=1))
        certain = at_tolerance | (np.abs(share - self.share_limit) > VECTOR_SAFETY * vector_error)
        possible = ~self.answer & ~(certain & ~inside)
        last = self.last_value(rank_values[self.answer])
        if last is not None:
            possible &= rank_values + error * self.value_slope(pairs.theta) >= last
        if not np.any(possible):
            return True
        if np.any(possible & inside) or np.any(pairs.relative[possible] > SPAN_RESIDUAL):
            return False
        span = np.ix_(possible, possible)
        return self._least_share(outside[span], total[span]) > self.share_limit

    @staticmethod
    def _least_share(outside, total) -> float:
        """Smallest share of any combination of the vectors behind the two matrices; 0 when they are too nearly
        dependent to tell."""
        import scipy.linalg
        scale = 1.0 / np.sqrt(np.real(np.diag(total)))
        combined = np.outer(scale, scale)
        try:
            return float(scipy.linalg.eigh(outside * combined, total * combined, eigvals_only=True)[0])
        except np.linalg.LinAlgError:
            return 0.0

    def _cut_at_edge(self, magnitude, rank_values, inside, error) -> bool:
        """Rule 5: whether a pair that may lie outside the k largest |theta| (their edge known to `error`; 0: every pair
        at the tolerance) takes a place in the answer from another one."""
        if error == 0.0 or np.count_nonzero(inside) <= self.n_answer:
            return False
        top = np.argsort(-rank_values[inside], kind='stable')[:self.n_answer]
        return bool(np.any(magnitude[inside][top] <= np.min(magnitude) + error))


class PartnerJudge:
    """judge of a search on the map deflated by the pairs found (search_beside): stops when none of the n_wanted Ritz
    values can be one of the eigenvalues theta (condition numbers `condition`) of the answer, or is one at the
    tolerance. A Ritz pair on its way to a second eigenvector of theta_w misses it by at most its residual x the
    condition number of theta_w (first order; the same for both by the symmetry that makes them equal), x
    VALUE_SAFETY. Afterwards: theta, vectors, condition and partner (bool)."""

    def __init__(self, n_wanted, tolerance, theta, condition):
        self.n_wanted, self.tolerance = int(n_wanted), max(float(tolerance), JUDGE_TOLERANCE_FLOOR)
        self.found_theta, self.found_condition = theta, condition
        self.theta = self.vectors = self.condition = self.partner = None

    def __call__(self, schur, residual_row, vectors_of) -> bool:
        pairs = _RitzPairs(schur, residual_row, self.n_wanted)
        distance = np.abs(pairs.theta[:, None] - self.found_theta[None, :])
        reach = (VALUE_SAFETY * self.found_condition[None, :] * pairs.residual[:, None]
                 + self.tolerance * np.abs(self.found_theta)[None, :])
        near = np.any(distance <= reach, axis=1)
        if np.any(near & (pairs.relative > self.tolerance)):
            return False
        self.theta, self.condition, self.partner = pairs.theta, pairs.condition, near
        self.vectors = vectors_of(pairs.coefficients) if np.any(near) else None
        return True


def completed_vectors(theta, vectors, matvec, new_theta, new_vectors, tolerance) -> np.ndarray:
    """Unit eigenvectors (n, k) of the map from those of the map deflated by the pairs theta, vectors
    (deflated_matvec): a new z is orthogonal to the found x_i, T z = theta z + sum a_i x_i, so its eigenvector is z + sum
    a_i / (theta - theta_i) x_i (a_i within the tolerance: none, a second vector of the same eigenvalue); one
    application each."""
    basis, triangle = np.linalg.qr(vectors)
    completed = np.array(new_vectors, dtype=np.complex128)
    for column, value in enumerate(new_theta):
        admixture = np.linalg.solve(triangle, np.conj(basis.T) @ matvec(new_vectors[:, column]))
        counts = np.abs(admixture) > tolerance * abs(value)
        completed[:, column] += vectors[:, counts] @ (admixture[counts] / (value - theta[counts]))
    return completed / np.linalg.norm(completed, axis=0)


def deflated_matvec(matvec, vectors):
    """matvec followed by the projection onto the orthogonal complement of the columns of `vectors` (eigenvectors of the
    map: the deflated map keeps every other eigenvalue, multiplicities included)."""
    rows = np.ascontiguousarray(np.linalg.qr(vectors)[0].T)

    def apply(vector):
        image = matvec(vector)
        return image - np.conj(rows @ np.conj(image)) @ rows
    return apply


def search_beside(search, matvec, first, start_vectors):
    """(theta, vectors, applications, complete): the answer of the PairJudge `first` (its search done), extended by the
    second eigenvectors that further searches orthogonal to it find (module header): search(map, judge, start) ->
    (applications, stopped), start_vectors: iterator of fresh random starts. complete False: a search did not settle, or
    MAX_SEARCHES kept finding pairs."""
    theta, vectors, condition = (first.theta[first.answer], first.vectors[:, first.answer],
                                 first.condition[first.answer])
    applications = 0
    if theta.size == 0:   # no pair whose second eigenvector could hide
        return theta, vectors, applications, True
    for _ in range(MAX_SEARCHES):
        rank_values = first.value_of(theta)
        last = first.last_value(rank_values)
        in_answer = np.ones(theta.size, dtype=bool) if last is None else rank_values >= last
        judge = PartnerJudge(max(first.n_wanted - theta.size, 1), first.tolerance, theta[in_answer],
                             condition[in_answer])
        rows = np.linalg.qr(vectors)[0]
        start = next(start_vectors)
        used, stopped = search(deflated_matvec(matvec, vectors), judge, start - rows @ (np.conj(rows.T) @ start))
        applications += used
        if not stopped:
            return theta, vectors, applications, False
        if not np.any(judge.partner):
            return theta, vectors, applications, True
        new = completed_vectors(theta, vectors, matvec, judge.theta[judge.partner], judge.vectors[:, judge.partner],
                                first.tolerance)
        applications += new.shape[1]
        kept = _shares(first.share_grams(new)) <= first.share_limit
        if not np.any(kept):
            return theta, vectors, applications, True
        theta = np.concatenate((theta, judge.theta[judge.partner][kept]))
        condition = np.concatenate((condition, judge.condition[judge.partner][kept]))
        vectors = np.concatenate((vectors, new[:, kept]), axis=1)
    return theta, vectors, applications, False


class AnswerSearch(NamedTuple):
    """What search_answer found: every pair at the tolerance that is not outside (the caller ranks and cuts them), the
    pairs thrown away, applications, whether every search settled, pairs at the tolerance, pairs asked for, the
    smallest |theta| among those (every pair above it was seen)."""
    theta: np.ndarray
    vectors: np.ndarray
    n_outside: int
    applications: int
    settled: bool
    n_accurate: int
    n_wanted: int
    reach: float


def judged_search_fits(n_unknowns, wide, default_basis, subspace_size=0) -> bool:
    """Whether search_answer of up to `wide` pairs can run (estimators too): eigs_host needs a basis far smaller than
    the problem."""
    return device_arnoldi_fits(n_unknowns, arnoldi_basis_size(wide, n_unknowns, subspace_size, default_basis))


def search_answer(eigen_solver, matvec, start_vector, n_answer, value_of, value_slope, share_grams, wide, narrow=None,
                  n_required=0, tolerance=0.0, share_limit=0.5, rank_gap=0.0, basis_of=lambda n_wanted: 0,
                  seed=0) -> AnswerSearch:
    """The n_answer highest-ranked eigenpairs of the map matvec that are not outside, among the `wide` largest |theta|
    (narrow: that many first, widened on the same Krylov decomposition when they hold fewer than n_required), by judged
    eigs_host searches (module header; PairJudge names the arguments) and the ones beside them. basis_of(n_wanted):
    default Arnoldi basis of the first search; start_vector gets a random share (module header); seed: of the random
    vectors."""
    n_unknowns = int(start_vector.size)
    start_vector = guarded_start_vector(start_vector, seed)
    if start_vector is None:
        raise ValueError('search_answer needs a nonzero start vector')

    def judge_of(n_wanted, required=0):
        return PairJudge(n_wanted, n_answer, tolerance, value_of, value_slope, share_grams, share_limit=share_limit,
                         rank_gap=rank_gap, n_required=required)

    def first_search(judge, resume=None):
        _, _, applications, stopped, state = eigen_solver.eigs_host(
            matvec, n_unknowns, judge.n_wanted, start_vector, default_basis=basis_of(judge.n_wanted), resume=resume,
            reserve_basis=basis_of(wide), judge=judge)
        return applications, stopped, state

    def search_deflated(deflated, judge, start):
        _, _, applications, stopped, _ = eigen_solver.eigs_host(
            deflated, n_unknowns, judge.n_wanted, start, judge=judge,
            default_basis=max(BESIDE_BASIS_PER_WANTED * judge.n_wanted, SCIPY_DEFAULT_BASIS))
        return applications, stopped

    n_wanted = wide if narrow is None else int(narrow)
    counted, solves = eigen_solver.operator_applications, eigen_solver.n_eigen_solves
    with span(eigen_solver.flow_step, SEARCH):
        judge = judge_of(n_wanted, n_required if n_wanted < wide else 0)
        applications, settled, state = first_search(judge)
        if n_wanted < wide and np.count_nonzero(judge.answer) < n_required:   # outside pairs took the narrow slots
            n_wanted = wide
            judge = judge_of(n_wanted)
            more, settled, state = first_search(judge, resume=state)
            applications += more
        del state   # its basis rows before the next search's
        random = np.random.default_rng(seed + 1)
        starts = (random.standard_normal(n_unknowns) + 1j * random.standard_normal(n_unknowns)
                  for _ in itertools.count())
        theta, vectors, more, complete = search_beside(search_deflated, matvec, judge, starts)
    # one eigen solve for the counters, completed_vectors' applications too
    eigen_solver.operator_applications, eigen_solver.n_eigen_solves = counted + applications + more, solves + 1
    return AnswerSearch(theta, vectors, int(np.count_nonzero(judge.share > judge.share_limit)), applications + more,
                        settled and complete, int(np.count_nonzero(judge.relative <= judge.tolerance)), n_wanted,
                        float(np.min(np.abs(judge.theta))))
