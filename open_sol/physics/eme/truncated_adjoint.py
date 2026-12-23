"""Exact derivative of the truncated 3D eigenmode expansion (host numpy): the transposed cascade, and the part of dJ/d
eps that the interfaces of a changed section add to the reciprocity integrals of adjoint.cross_section_gradient (the
optimization study of em_eme_3d)."""
# The scheme is differentiated as it is solved: N kept modes per section, interfaces (I + P P^T)^-1 on the kept modes.
# <u, v> = sum w u v (ModeSet weights). dJ = 2 Re(...) of every complex expression below.
# 1. Truncated interfaces are not reciprocal, so the adjoint amplitudes a~ (forward, lo end), b~ (backward, hi end) come
#    from the transposed S-matrices (transposed_amplitudes), not from Cascade.section_amplitudes.
# 2. A change of eps between two planes inside a section with the unchanged kept modes on both sides changes the
#    S-matrix by exactly the reciprocity integral of the kept fields: at the virtual interfaces changed |
#    unchanged modes the parts of de, dh outside the kept modes enter in second order only. So cross_section_gradient
#    with the pairs of (a, b, a~, b~) is exact for every slice boundary inside a section.
# 3. The outermost slice of a section ends at a real interface instead. Its cotangents minus those of the virtual one,
#    at one end with own incident amplitudes a, neighbour's d, transposed a~, d~, P = <e_own, h_other>,
#    Q = <e_other, h_own>, K = (I + P P^T)^-1, K' = (I + Q Q^T)^-1:
#      w = 2 K a, y = K (a~ + P d~):    P_bar = w (d~ - P^T y)^T - y (P^T w)^T
#      z = 2 K' d, x = K' (d~ + Q a~):  Q_bar = z (a~ - Q^T x)^T - x (Q^T z)^T
#      own outgoing b = w - a + Q^T z, transposed b~ = 2 y - a~, and the virtual pair is the same with P = Q = I, d = b.
#    First-order modes: with p_lm = <h_l, dP h_m>, q_lm = <e_l, dQ e_m> of beta e = P h, beta h = Q e, the kept part of
#    de_m, dh_m is a common rotation (no effect on an interface) plus +-(p - q) / (2 (beta_l + beta_m)) (regular for
#    degenerate kept modes), and the rest follows from one adjoint solve per kept mode in the complement of them:
#      (A - beta_m^2 B) X_m = B Q E_m + beta_m B H_m,  Y_m = (P X_m - E_m) / beta_m
#    with E_m = sum_n Q_bar_nm e_other,n and H_m = sum_n P_bar_mn h_other,n less their kept parts. As point products in
#    the units of slice_products (factor -j omega eps0 / 2): 2j e_m (sum_l G_ml e_l - Y_m), 2j Ez_m (sum_l G_ml Ez_l +
#    Ez[X_m]), G = Gamma / (2 (beta_m + beta_l)), Gamma = Q^T Q_bar - P_bar P^T + virtual P_bar - virtual Q_bar.
# E_m, H_m have rank 2 per end, so one block Krylov space of (A - sigma B)^-1 B from at most 8 columns serves every kept
# mode: one factorisation and some tens of block solves per section, whatever the number of design variables.
# Checked: the kept modes are orthonormal (the rotation then drops out: Gamma is symmetric for any P, Q), the interface
# S-matrix is the one the cascade used (modes solved again may come back with other signs), and no dropped mode is
# degenerate with a kept one (the cut has no derivative there: _MAX_AMPLIFICATION).
from dataclasses import dataclass

import numpy as np

from ...core.constants import ETA0
from .interfaces import overlap_matrix

_CONSISTENCY_TOLERANCE = 1e-6    # interface S-matrix against the mode sets, <e_l, h_m> against the identity
_KRYLOV_TOLERANCE = 1e-8         # residual of (I - s T) X = T F / |T F| of each kept mode
_KRYLOV_FLOOR = 1e-3             # right-hand sides below this share of the largest are solved to the largest's scale
_DEFLATION = 1e-11               # directions of a new block below this share of it are dropped
KRYLOV_BASIS_LIMIT = 600         # basis vectors of the active unknowns before the solve is given up
KRYLOV_BASIS_TYPICAL = 200       # the estimators' count (uncalibrated)
_MAX_AMPLIFICATION = 1e6         # |X| / |T F|: a kept mode this close (relative beta^2) to a dropped one


def transposed_amplitudes(cascade, interfaces, cotangents):
    """[(forward (N_k,) at the lo end, backward (N_k,) at the hi end)] of every section in the transposed network driven
    by cotangents {face: amplitudes on the port modes}; interfaces[k] = the SMatrix after section k."""
    n_sections = len(cascade.phases)
    if len(interfaces) != n_sections - 1:
        raise ValueError(f'transposed_amplitudes: {n_sections} sections need {n_sections - 1} interfaces, got '
                         f'{len(interfaces)}')
    forward = [np.zeros(phase.size, dtype=np.complex128) for phase in cascade.phases]
    backward = [np.zeros(phase.size, dtype=np.complex128) for phase in cascade.phases]
    if 'lo' in cotangents:
        incident = np.asarray(cotangents['lo'], dtype=np.complex128)
        for index, phase in enumerate(cascade.phases):
            if index:
                link = interfaces[index - 1]
                returned = phase[:, None] * cascade.right_s11[index].T * phase[None, :]
                incident = np.linalg.solve(np.eye(phase.size) - link.s22.T @ returned,
                                           link.s12.T @ (cascade.phases[index - 1] * incident))
            forward[index] += incident
            backward[index] += cascade.right_s11[index].T @ (phase * incident)
    if 'hi' in cotangents:
        incident = np.asarray(cotangents['hi'], dtype=np.complex128)
        for index in range(n_sections - 1, -1, -1):
            phase = cascade.phases[index]
            if index < n_sections - 1:
                link = interfaces[index]
                returned = phase[:, None] * cascade.left_s22[index].T * phase[None, :]
                incident = np.linalg.solve(np.eye(phase.size) - link.s11.T @ returned,
                                           link.s21.T @ (cascade.phases[index + 1] * incident))
            backward[index] += incident
            forward[index] += cascade.left_s22[index].T @ (phase * incident)
    return list(zip(forward, backward))


@dataclass(frozen=True, eq=False)
class EndTerms:
    """Cotangents of one section end (module header 3): kernel (N, N) = G [m]; columns_e / columns_h (2, M) the
    neighbour fields E, H without their kept parts, coefficients (4, N): E_m = c_0m E_0 + c_1m E_1, beta_m H_m = c_2m
    H_0 + c_3m H_1."""
    kernel: np.ndarray
    columns_e: np.ndarray
    columns_h: np.ndarray
    coefficients: np.ndarray


def end_terms(own, other, reflection, transmission, incident, transposed_incident, neighbour, transposed_neighbour):
    """EndTerms of the end of a section with ModeSet own at its interface to ModeSet other: the amplitudes incident on
    the interface from both sides, of the field and of the transposed network; reflection, transmission = the
    interface's blocks for incidence from the own side, as the cascade used them."""
    to_other, to_own = overlap_matrix(own, other), overlap_matrix(other, own)   # P, Q
    eye = np.eye(own.n_modes, dtype=np.complex128)
    inverse = np.linalg.inv(eye + to_other @ to_other.T)
    for solved, again in ((reflection, 2.0 * inverse - eye), (transmission, 2.0 * to_other.T @ inverse)):
        mismatch = float(np.max(np.abs(again - solved)))
        if not mismatch <= _CONSISTENCY_TOLERANCE * max(1.0, float(np.max(np.abs(solved)))):
            raise RuntimeError('EME exact gradient: the section modes no longer belong to the solved interface (its '
                               f'S-matrix differs by {mismatch:.2g}): modes solved again came back in another form; '
                               'use fewer modes or sections, so that every mode set stays in the mode cache')
    w = 2.0 * inverse @ incident
    y = inverse @ (transposed_incident + to_other @ transposed_neighbour)
    gram = np.eye(other.n_modes, dtype=np.complex128) + to_own @ to_own.T
    z, x = np.linalg.solve(gram, np.stack((2.0 * neighbour, transposed_neighbour + to_own @ transposed_incident),
                                          axis=1)).T
    h_first, h_second = transposed_neighbour - to_other.T @ y, to_other.T @ w   # H_m = w_m h_first - y_m h_second
    e_first, e_second = transposed_incident - to_own.T @ x, to_own.T @ z       # E_m = e_first_m z - e_second_m x
    cotangent_p = np.outer(w, h_first) - np.outer(y, h_second)
    cotangent_q = np.outer(z, e_first) - np.outer(x, e_second)
    outgoing = w - incident + e_second
    transposed_outgoing = 2.0 * y - transposed_incident
    difference = 0.5 * (transposed_outgoing - transposed_incident)
    mean = 0.5 * (transposed_outgoing + transposed_incident)
    virtual_p = np.outer(incident, difference) - np.outer(mean, incident)
    virtual_q = -np.outer(outgoing, difference) - np.outer(mean, outgoing)
    gamma = to_own.T @ cotangent_q - cotangent_p @ to_other.T + virtual_p - virtual_q   # symmetric but for round-off
    kernel = 0.25 * (gamma + gamma.T) / (own.k[:, None] + own.k[None, :])
    # the kept parts of E and H are in the kernel already
    e_rows, h_rows = np.stack((z, x)), np.stack((h_first, h_second))
    return EndTerms(kernel=kernel, columns_e=_remainder(e_rows @ other.e, (e_rows @ to_own) @ own.e),
                    columns_h=_remainder(h_rows @ other.h, (h_rows @ to_other.T) @ own.h),
                    coefficients=np.stack((e_first, -e_second, own.k * w, -own.k * y)))


def _remainder(rows, kept):
    """rows less their kept parts; a remainder of round-off size (the kept modes are complete) is exactly 0."""
    remainder = rows - kept
    remainder[np.linalg.norm(remainder, axis=1) <= _DEFLATION * np.linalg.norm(rows, axis=1)] = 0.0
    return remainder


def _h_from_e(system, active, e_rows):
    """(2 P, n) B Q e on the operator's [h_x; h_y] (eta0 H) of matching vectors e_rows (n, 2 P) = [E_x; -E_y]."""
    n_points = e_rows.shape[1] // 2
    e_x = (e_rows[:, :n_points] * active[n_points:]).T        # E_x shares the h_y points, E_y the h_x points
    minus_e_y = (e_rows[:, n_points:] * active[:n_points]).T
    h_z = -1j / (system.k0 * system.mu_z)[:, None] * (system.dx_h @ minus_e_y + system.dy_h @ e_x)
    return np.concatenate((system.k0 * minus_e_y + 1j * system.inv_eyy[:, None] * (system.dx_e @ h_z),
                           system.k0 * e_x + 1j * system.inv_exx[:, None] * (system.dy_e @ h_z)))


def _e_from_h(system, h_columns):
    """((n, 2 P) P h = [E_x; -E_y] matching vectors times beta, (n, P) E_z) of h_columns (2 P, n) = eta0 [H_x; H_y]."""
    n_points = h_columns.shape[0] // 2
    h_x, h_y = h_columns[:n_points], h_columns[n_points:]
    e_z = system.inv_ezz[:, None] * (system.dx_e @ h_y - system.dy_e @ h_x) / (1j * system.k0)
    e_x = system.k0 * system.mu_y[:, None] * h_y + 1j * (system.dx_h @ e_z)
    minus_e_y = system.k0 * system.mu_x[:, None] * h_x - 1j * (system.dy_h @ e_z)
    return np.concatenate((e_x, minus_e_y)).T, e_z.T


def _orthonormal(block, reference):
    """((n, r) orthonormal basis of the columns of block, (r, q) coordinates): directions below _DEFLATION of
    reference dropped."""
    vectors, values, rows = np.linalg.svd(block, full_matrices=False)
    kept = values > _DEFLATION * reference
    return vectors[:, kept], values[kept, None] * rows[kept]


def _shifted_solutions(matrix, start, shifts, right_hand_sides, tolerances):
    """((n_rhs, columns) least-squares solutions of (I - s T) V y = V start c on the Krylov space with the block
    Hessenberg matrix, True when every residual is within its tolerance): one batched QR over the right-hand sides."""
    n_rows, n_columns = matrix.shape
    identity = np.eye(n_rows, n_columns, dtype=np.complex128)
    q, r = np.linalg.qr(identity[None] - shifts[:, None, None] * matrix[None])
    targets = np.zeros((shifts.size, n_rows), dtype=np.complex128)
    targets[:, :start.shape[0]] = right_hand_sides @ start.T
    projected = np.einsum('mij,mi->mj', q.conj(), targets)
    solutions = np.linalg.solve(r, projected[..., None])[..., 0]
    residuals = np.linalg.norm(targets - np.einsum('mij,mj->mi', q, projected), axis=1)
    return solutions, bool(np.all(residuals <= tolerances))


def complement_solutions(problem, factorization, modes, columns, coefficients):
    """(2 P, S N) solutions X of (A - beta_m^2 B) X = columns coefficients[s, :, m] in the complement of the kept modes
    (order s N + m) and the block solves made: problem = the section's CrossSectionProblem, factorization of its shifted
    operator, columns (2 P, q) right-hand sides on [h_x; h_y], coefficients (S, q, N)."""
    active = problem.active_index
    n_points = modes.e.shape[1] // 2
    order = np.concatenate((np.arange(n_points, 2 * n_points), np.arange(n_points)))[active]   # H_y, H_x -> h_x, h_y
    left = (modes.e * modes.weights[None, :])[:, order]
    right = modes.h[:, order].T
    b_diagonal = problem.b_active.diagonal()[:, None]

    def complement(block):
        return block - right @ (left @ block)

    def apply(block):
        return complement(factorization.solve_host_block(b_diagonal * block))

    sizes = np.max(np.abs(coefficients), axis=(0, 2))
    used = sizes > 0.0
    solutions = np.zeros((2 * n_points, coefficients.shape[0] * modes.n_modes), dtype=np.complex128)
    first = complement(factorization.solve_host_block(columns[active][:, used] * sizes[used])) if used.any() else None
    largest = 0.0 if first is None else float(np.linalg.norm(first))
    if not np.isfinite(largest):
        raise RuntimeError('EME exact gradient: a cross-section solve returned non-finite values')
    if largest == 0.0:
        return solutions, 0
    right_hand_sides = np.moveaxis(coefficients[:, used] / sizes[used][:, None], 1, 2).reshape(-1, int(used.sum()))
    shifts = np.tile(modes.k ** 2 - problem.shift, coefficients.shape[0])
    vectors, start = _orthonormal(first, largest)
    norms = np.linalg.norm(right_hand_sides @ start.T, axis=1)
    tolerances = _KRYLOV_TOLERANCE * np.maximum(norms, _KRYLOV_FLOOR * float(np.max(norms)))
    basis = np.empty((active.size, min(KRYLOV_BASIS_LIMIT, active.size) + vectors.shape[1]), dtype=np.complex128,
                     order='F')
    size = vectors.shape[1]
    basis[:, :size] = vectors
    matrix = np.zeros((basis.shape[1] + size, basis.shape[1]), dtype=np.complex128)
    done, solves, next_check = 0, 1, 1   # basis[:, done:size] = the block not multiplied yet
    while True:
        block = apply(basis[:, done:size])
        solves += 1
        reference = float(np.linalg.norm(block))
        for _ in range(2):   # Gram-Schmidt twice: orthogonal to round-off
            overlaps = basis[:, :size].conj().T @ block
            block -= basis[:, :size] @ overlaps
            matrix[:size, done:size] += overlaps
        fresh, coordinates = _orthonormal(block, reference)
        exhausted = fresh.shape[1] == 0    # an invariant space: its solution is exact
        rows = size + fresh.shape[1]
        matrix[size:rows, done:size] = coordinates
        full = rows > basis.shape[1]
        done = size
        if solves > next_check or exhausted or full:
            small, converged = _shifted_solutions(matrix[:rows, :done], start, shifts, right_hand_sides, tolerances)
            if converged:
                break
            if exhausted or full:
                raise RuntimeError(f'EME exact gradient: the mode derivatives did not converge in {solves} block '
                                   f'solves ({done} basis vectors): a kept mode lies too close to a dropped one; raise '
                                   'or lower n_modes by one')
            next_check = solves + solves // 4   # the check costs N done^3: at growing intervals
        basis[:, size:rows] = fresh
        size = rows
    amplification = np.linalg.norm(small, axis=1) / np.maximum(norms, tolerances)
    if not float(np.max(amplification)) <= _MAX_AMPLIFICATION:
        worst = int(np.argmax(amplification)) % modes.n_modes + 1
        raise RuntimeError(f'EME exact gradient: kept mode {worst} is degenerate with a dropped mode, so the cut after '
                           f'{modes.n_modes} modes has no derivative; raise or lower n_modes by one')
    solutions[active] = basis[:, :done] @ small.T
    return solutions, solves


def end_products(modes, problem, factorization, slices):
    """([(transverse (2 P,), longitudinal (P,)) per entry of slices], block solves): the point products an end slice of
    a section adds to slice_products (units of its rows), slices = one list of EndTerms per outermost slice (both ends
    of a one-slice section in one list)."""
    system, layout = problem.system, problem.layout
    defect = float(np.max(np.abs(overlap_matrix(modes, modes) - np.eye(modes.n_modes))))
    if not defect <= _CONSISTENCY_TOLERANCE:   # NaN fails too
        raise RuntimeError(f'EME exact gradient: the section modes are not orthogonal (defect {defect:.2g}): two '
                           'of them are nearly degenerate; change n_modes or n_eff_guess')
    n_points = modes.e.shape[1] // 2
    ends = [(index, terms) for index, group in enumerate(slices) for terms in group]
    columns, coefficients = [], np.zeros((len(slices), 4 * len(ends), modes.n_modes), dtype=np.complex128)
    for position, (index, terms) in enumerate(ends):
        h_rows = np.concatenate((terms.columns_h[:, n_points:], terms.columns_h[:, :n_points]), axis=1)
        columns.append(_h_from_e(system, layout.active, terms.columns_e))
        columns.append(system.b_diagonal[:, None] * (ETA0 * h_rows.T))
        coefficients[index, 4 * position:4 * position + 4] = terms.coefficients
    solutions, solves = complement_solutions(problem, factorization, modes, np.concatenate(columns, axis=1),
                                             coefficients)
    e_z = modes.profiles[:, 2, :]
    products = []
    for index, group in enumerate(slices):
        first = index * modes.n_modes
        beta_y, z_response = _e_from_h(system, solutions[:, first:first + modes.n_modes])
        kernel = np.zeros((modes.n_modes, modes.n_modes), dtype=np.complex128)
        for terms in group:   # Y_m = (P X_m - E_m) / beta_m
            kernel += terms.kernel
            beta_y -= terms.coefficients[:2].T @ terms.columns_e
        transverse = np.sum(modes.e * (kernel @ modes.e - beta_y / modes.k[:, None]), axis=0)
        longitudinal = np.sum(e_z * (kernel @ e_z + z_response), axis=0)
        products.append((2j * transverse, 2j * longitudinal))
    return products, solves
