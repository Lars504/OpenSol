"""Semi-analytical finite element (SAFE) modes of a uniform elastic waveguide cross-section on the trace of the 3D
Lagrange space (the waveguide ports of solid_mechanics_3d, ports_fem3d): the port plane's faces (section_faces), the
section operators K1, K2, K3, M (SectionOperators), the dense mode solve at a frequency with forward / backward pairing,
reciprocity normalisation to 1 W, ranking and classification (SectionModes). Host numpy / scipy."""
# Waveguide along the port axis d (coordinate s), cross-section in the plane (u, v) = fem.nedelec_faces3d.port_frame(d).
# Semi-discrete field u(u, v, s) = sum_a N_a(u, v) U_a(s) with N_a the trace of the 3D Lagrange basis on the plane
# faces (DofMap3D.face_local_dofs + assembly3d._face_basis: no 2D renumbering, so a plane dof IS a 3D dof and plane
# vectors read / write the 3D numbering 3 x dof + component, global x / y / z components). Strain = B_t U + B_d U'
# with B_t = strain_operator_3d of the in-plane gradients and B_d that of the gradient N e_d. Energy per length gives
#     K1 = int B_t^T C B_t dA, K2 = int B_t^T C B_d dA, K3 = int B_d^T C B_d dA (positive definite), M = int rho N N dA
# (C = C (1 + j eta) of the owner elements; constant along s: the guide must be uniform through the slab, the plane
# and the PML behind it) and the Euler-Lagrange equation K1 U + (K2 - K2^T) U' - K3 U'' - omega^2 M U = f delta(s - s0).
# Generalised traction (the consistent nodal force int N^T sigma e_d dA of the +s side's stress) T = K2^T U + K3 U'.
# Mode U e^{-j k s} (exp(+j omega t): Re k > 0 travels toward +s): A(k) U = 0, A(k) = K0 + k G + k^2 K3 with K0 = K1 -
# omega^2 M and G = j (K2^T - K2) (G^T = -G, so A(k)^T = A(-k): the backward partner of k is the left null vector, and
# modes come in pairs k, -k); its traction T = (K2^T - j k K3) U. Solved as lambda = j k: (K0 + lambda H - lambda^2
# K3) U = 0, H = K2^T - K2, real for a lossless section (a real nonsymmetric eig, ~4x cheaper than complex), linearised
# z = [U; lambda U]: lambda z = [[0, I], [K3^-1 K0, K3^-1 H]] z (K3^-1 K1, K3^-1 M, K3^-1 H precomputed once per
# section; one dense eig of size 2N per frequency, N = 3 x plane dofs <= SAFE_DENSE_UNKNOWNS).
# Reciprocity: R(a, b) = U_a^T T_b - U_b^T T_a is independent of s for two solutions of the homogeneous equation and
# R(m, n) = 0 unless k_n = -k_m (bi-orthogonality, exact for the discrete modes). Power along +s (time average): P =
# -(omega / 2) Im(U^H T); a lossless propagating pair has U_- = conj(U_+) and R(U_+, U_-) = 4 j P / omega.
# Normalisation (every pair, lossy and evanescent ones too): R(U_+, U_-) = 4 j / omega, the forward mode scaled so
# |R| of the unit-norm pair gives |P| = 1 W for lossless propagating modes (U_- = conj(U_+) then follows), phase: the
# largest |U_+| entry real positive (ties within PHASE_TIE_RTOL broken by component, then the (u, v) coordinates of
# the dof: the same rule on translated port meshes gives the same phase). Classification: propagating when |Im k| <=
# max(PROPAGATING_RTOL, eta_max) |k| + K_FLOOR k_ref (k_ref = omega / the slowest sqrt(diag K3 / diag M)); forward =
# P > 0 for propagating modes (backward-wave branches included), Im k < 0 (decay toward +s) for the others. Ranking:
# propagating by descending |Re k| (the fundamental flexural, torsional and longitudinal modes first, higher orders
# near cutoff last), then evanescent by ascending |Im k| (the slowest decaying). Exactly degenerate propagating clusters
# (|dk| <= DEGENERATE_RTOL |k|, lossless) get a deterministic basis: power-orthonormal (the Hermitian cross power) and
# diagonal in the u-component kinetic content (u-polarised first); near degeneracy (<= NEAR_DEGENERATE_RTOL) is
# reported (the channel identity may swap with frequency). Refinement: the companion eig resolves small |k| only to
# ~eps |A| (|A| ~ 1 / h^2 of the section mesh), so every kept pair is refined by REFINE_STEPS two-sided inverse
# iterations on the N x N pencil A(k) (one dense LU per step; right vectors A(k) X = M U, left A(k)^T Y = M U_- give
# the partner, A(k)^T = A(-k)) with the two-sided Rayleigh quotient y^T A(k) x = 0 for k; a degenerate cluster
# iterates as a block (QR) at its mean k, its members' k kept.
# Bases: SectionModes also keeps every forward and every backward mode of the eig (N each, unit norm, unrefined; the
# kept pairs at forward_slots / backward_slots): a port launches through the whole outgoing set (ports_fem3d).
import math
from dataclasses import dataclass, replace

import numpy as np

from ...core.model_check import STRICT
from ...fem.nedelec_faces3d import port_frame

SAFE_DENSE_UNKNOWNS = 1800      # 3 x plane dofs of the dense SAFE solve (2N eig, ~256 N^2 B); larger is refused
PROPAGATING_RTOL = 1e-6         # |Im k| / |k| of a lossless propagating mode (round-off), raised to the section's eta
K_FLOOR = 1e-4                  # x k_ref: absolute |Im k| floor of the propagating test (eig round-off ~ eps |A| / |k|)
PAIR_RTOL = 1e-3                # |k_forward + k_backward| / (|k| + floor) of an accepted pair (before refinement)
REFINE_STEPS = 2                # two-sided inverse iteration steps per kept pair (dense LU of A(k) each)
DEGENERATE_RTOL = 1e-6          # |dk| / |k| of an exactly degenerate cluster (deterministic basis)
NEAR_DEGENERATE_RTOL = 1e-3     # |dk| / |k| reported as near degenerate
PHASE_TIE_RTOL = 1e-6           # |U| within this of the largest entry: a phase reference candidate
BIORTHOGONALITY_WARNING = 1e-6  # max |R omega / 4 - j I| of the kept pairs above which a port warns
_MASS_RTOL = 1e-10              # sum of the scalar section mass vs int rho dA (assembly self-check)


@dataclass(frozen=True, eq=False)
class SectionFaces:
    """The cross-section of a port plane: faces (fem.nedelec_faces3d.FaceSet, owners = the device-side solid elements,
    every one flat), axis d, position [m], side (+1: the device lies at larger s, -1 at smaller), slab (int64
    device-side solid elements touching a plane node: the 3D traction's rows)."""
    faces: object
    axis: int
    position: float
    side: int
    slab: np.ndarray


def section_faces(mesh, axis, position, side, solid, window, model_check=STRICT) -> SectionFaces:
    """SectionFaces of the plane x_axis = position [m] of a tetrahedron mesh with the device on `side` (+1 / -1): the
    mesh faces on the plane with a solid window element on the device side (void faces ignored). ValueError when the
    plane cuts a solid window element, no solid face lies there, a face is curved, a solid shell (PML) element touches
    the plane on the device side (the cross-section runs into a transverse PML); model_check.refuse when the solid
    cross-section behind the plane differs from the device side's (the guide must continue unchanged behind the
    port)."""
    from ...fem.mesh3d import plane_slack
    from ...fem.nedelec_faces3d import face_set
    axis, side, position = int(axis), int(side), float(position)
    if axis not in (0, 1, 2) or side not in (1, -1):
        raise ValueError(f'section_faces: axis must be 0..2 and side +1 / -1, got {axis!r}, {side!r}')
    solid = np.asarray(solid, dtype=bool)
    window = np.asarray(window, dtype=bool)
    points = mesh.points
    slack = plane_slack(mesh.bounds)
    name = f"{'xyz'[axis]} = {position:.6g} m"
    coordinates = points[mesh.tets[solid & window], axis]          # (m, 4)
    cut = (coordinates.min(axis=1) < position - slack) & (coordinates.max(axis=1) > position + slack)
    if cut.any():
        raise ValueError(f'the port plane {name} cuts {int(cut.sum())} solid elements: put it on a node plane of the '
                         'mesh (the PML interface, or a face of a geometry object)')
    candidates = np.flatnonzero((np.abs(points[:, axis][mesh.faces] - position) <= slack).all(axis=1)).astype(np.int64)
    pairs = mesh.face_elements[candidates].astype(np.int64)
    exists = pairs >= 0
    safe = np.maximum(pairs, 0)
    sides = np.sign(mesh.centroids(safe.ravel())[:, axis] - position).reshape(pairs.shape)
    front = exists & (sides == side)
    device = front & solid[safe] & window[safe]
    if (device.sum(axis=1) > 1).any():
        raise ValueError(f'the port plane {name}: a face has two device-side owners (a bug in the mesh faces)')
    keep = device.any(axis=1)
    if not keep.any():
        raise ValueError(f'the port plane {name} has no solid face on its device side (the guide must reach the '
                         'plane)')
    shell = front & solid[safe] & ~window[safe]
    if shell.any():
        raise ValueError(f'the port plane {name} meets {int(shell.any(axis=1).sum())} solid PML-shell elements on '
                         'its device side: the cross-section runs into a transverse PML (keep the guide inside the '
                         'window across the port, or turn that PML off)')
    behind = (exists & (sides == -side) & solid[safe]).any(axis=1)
    if not np.array_equal(behind, keep):
        model_check.refuse(f'the port plane {name}: the solid cross-section behind the plane differs from the device '
                           f'side on {int(np.sum(behind != keep))} faces; the guide must continue unchanged behind the '
                           'port (into its PML)',
                           'the modes are those of the device-side section, and the waves behind the port reflect at '
                           'the change: S divides out what returns in the excited channels, but evanescent and other '
                           'modes stirred up there bias S (check the leakage and the energy balance)',
                           key=(name, 'section behind'))
    faces = candidates[keep]
    owners = np.where(device[keep, 0], pairs[keep, 0], pairs[keep, 1])
    result = face_set(mesh, faces, owners)
    if result.curved is not None and result.curved.any():
        raise ValueError(f'the port plane {name} has {int(result.curved.sum())} curved faces (the SAFE section is '
                         'flat): keep curved boundaries off the port plane')
    plane_nodes = np.unique(result.nodes)
    on_device = np.flatnonzero(solid & window & (np.sign(mesh.centroids()[:, axis] - position) == side))
    touches = np.isin(mesh.tets[on_device], plane_nodes).any(axis=1)
    return SectionFaces(faces=result, axis=axis, position=position, side=side,
                        slab=on_device[touches].astype(np.int64))


def _dense_sum(local, blocks, size) -> np.ndarray:
    """Dense (size, size) sum of element blocks (k, n, n) at local indices (k, n) (np.bincount, no np.add.at)."""
    index = (local[:, :, None] * size + local[:, None, :]).ravel()
    real = np.bincount(index, weights=np.ascontiguousarray(blocks.real).ravel(), minlength=size * size)
    if not np.iscomplexobj(blocks):
        return real.reshape(size, size)
    imaginary = np.bincount(index, weights=np.ascontiguousarray(blocks.imag).ravel(), minlength=size * size)
    return (real + 1j * imaginary).reshape(size, size)


class SectionOperators:
    """Dense K1, K2, K3, M (module header) of a SectionFaces on a Lagrange P1 / P2 DofMap3D: dofs (p,) the plane's
    full scalar dofs (ascending), rows (3 p,) their vector rows 3 dof + component (the SAFE unknown order), points (p,
    3) the dof points, lossy (any eta > 0: complex operators), loss (the largest eta), slowest_speed [m/s] (the
    smallest sqrt(diag K3 / diag M): the k scale). ValueError above SAFE_DENSE_UNKNOWNS unknowns or for an owner
    without density."""

    def __init__(self, dofs, section, stiffness, loss_factor, density):
        from ...fem.assembly3d import _face_basis, _face_basis_derivatives
        from ...fem.elasticity3d import strain_operator_3d
        from ...fem.quadrature3d import triangle_face_rule
        faces = section.faces
        axis = section.axis
        owners = faces.elements
        order = int(dofs.order)
        local = dofs.face_local_dofs(faces.faces)                               # (k, n) full scalar dofs
        self.dofs, inverse = np.unique(local, return_inverse=True)
        inverse = inverse.reshape(local.shape).astype(np.int64)
        count = int(self.dofs.size)
        self.n_unknowns = 3 * count
        if self.n_unknowns > SAFE_DENSE_UNKNOWNS:
            raise ValueError(f'the port cross-section has {self.n_unknowns} SAFE unknowns (3 x {count} plane dofs) > '
                             f'{SAFE_DENSE_UNKNOWNS}: the dense mode solve would take minutes and GB per frequency; '
                             'coarsen the mesh at the port (a sparse shift-invert SAFE solve is not built)')
        self.axis, self.side, self.position = axis, section.side, section.position
        self.rows = (3 * self.dofs[:, None] + np.arange(3)).ravel()
        self.points = dofs.dof_points()[self.dofs]
        from ...fem.mesh3d import plane_slack
        off_plane = np.abs(self.points[:, axis] - section.position) > plane_slack(dofs.mesh.bounds)
        if off_plane.any():
            raise RuntimeError(f'{int(off_plane.sum())} port dof points lie off the port plane (a bug in the face '
                               'trace map)')
        rho = np.asarray(density, dtype=np.float64)[owners]
        if not (rho > 0.0).all():
            raise ValueError('a port face owner has no density rho > 0')
        eta = np.asarray(loss_factor, dtype=np.float64)[owners]
        self.loss = float(eta.max()) if eta.size else 0.0
        self.lossy = self.loss > 0.0
        material = np.asarray(stiffness, dtype=np.float64)[owners]               # (k, 6, 6)
        if self.lossy:
            material = material * (1.0 + 1j * eta)[:, None, None]
        bary, rule_weights = triangle_face_rule(2 * order)
        values = _face_basis(order, bary)                                       # (q, n)
        derivatives = _face_basis_derivatives(order, bary)                     # (q, n, 2) along (s, t) = (b1, b2)
        gradients = np.einsum('qna,kac->kqnc', derivatives, faces.gradients[:, 1:3, :])   # (k, q, n, 3) in-plane
        gradients[..., axis] = 0.0
        along = np.zeros_like(gradients)
        along[..., axis] = values[None]
        transverse = strain_operator_3d(gradients)                              # (k, q, 6, 3 n)
        axial = strain_operator_3d(along)
        weights = faces.areas[:, None] * rule_weights[None, :]                  # (k, q)
        stress_t = np.matmul(material[:, None], transverse)                     # C B_t
        stress_d = np.matmul(material[:, None], axial)                          # C B_d
        vector = (3 * inverse[:, :, None] + np.arange(3)).reshape(len(inverse), -1)   # (k, 3 n)
        size = self.n_unknowns
        self.k1 = _dense_sum(vector, np.einsum('kq,kqai,kqaj->kij', weights, transverse, stress_t), size)
        self.k2 = _dense_sum(vector, np.einsum('kq,kqai,kqaj->kij', weights, transverse, stress_d), size)
        self.k3 = _dense_sum(vector, np.einsum('kq,kqai,kqaj->kij', weights, axial, stress_d), size)
        scalar = np.einsum('kq,qi,qj->kij', weights * rho[:, None], values, values)    # (k, n, n)
        expected = float(np.sum(rho * faces.areas))
        if abs(float(scalar.sum()) - expected) > _MASS_RTOL * expected:
            raise RuntimeError(f'the SAFE section mass {float(scalar.sum()):.12g} != int rho dA {expected:.12g} (a bug '
                               'in the face basis)')
        blocks = np.einsum('kab,cd->kacbd', scalar, np.eye(3)).reshape(vector.shape[0], vector.shape[1],
                                                                        vector.shape[1])   # (k, 3 n, 3 n)
        self.mass = _dense_sum(vector, blocks, size)
        diagonal_mass = np.diag(self.mass).real
        self.slowest_speed = float(np.sqrt(np.min(np.abs(np.diag(self.k3))[diagonal_mass > 0.0]
                                                  / diagonal_mass[diagonal_mass > 0.0])))
        self._reduced = None   # (K3^-1 K1, K3^-1 M, K3^-1 H) of the dense solve, made on first use

    def traction(self, vectors, wavenumbers) -> np.ndarray:
        """(N, m) T = (K2^T - j k K3) U of mode vectors U (N, m) at their wavenumbers k (m,)."""
        return self.k2.T @ vectors - 1j * (self.k3 @ vectors) * np.asarray(wavenumbers)[None, :]

    def _reduced_operators(self):
        if self._reduced is None:
            import scipy.linalg
            coupling = self.k2.T - self.k2
            solved = scipy.linalg.solve(self.k3, np.hstack([self.k1, self.mass.astype(self.k1.dtype), coupling]),
                                        assume_a='sym', check_finite=True)
            size = self.n_unknowns
            self._reduced = (solved[:, :size], solved[:, size:2 * size], solved[:, 2 * size:])
        return self._reduced

    def modes(self, omega, n_evanescent=0) -> 'SectionModes':
        """SectionModes at omega [rad/s] > 0: every propagating pair, then the n_evanescent least decaying evanescent
        ones (module header: one dense eig of size 2N); RuntimeError when the eig fails or a pair has no partner."""
        import scipy.linalg
        from scipy.optimize import linear_sum_assignment
        omega = float(omega)
        if not (math.isfinite(omega) and omega > 0.0):
            raise ValueError(f'SAFE modes need omega > 0, got {omega!r}')
        stiffness, mass, coupling = self._reduced_operators()
        size = self.n_unknowns
        companion = np.zeros((2 * size, 2 * size), dtype=stiffness.dtype)
        companion[:size, size:] = np.eye(size)
        companion[size:, :size] = stiffness - (omega * omega) * mass
        companion[size:, size:] = coupling
        eigenvalues, vectors = scipy.linalg.eig(companion, overwrite_a=True, check_finite=False)
        if not np.all(np.isfinite(eigenvalues)):
            raise RuntimeError(f'the SAFE eigenproblem at {omega / (2.0 * math.pi):.6g} Hz gave non-finite wavenumbers')
        wavenumbers = -1j * eigenvalues
        shapes = vectors[:size]
        shapes = shapes / np.linalg.norm(shapes, axis=0)[None, :]
        tractions = self.traction(shapes, wavenumbers)
        power = -0.5 * omega * np.imag(np.einsum('ij,ij->j', np.conj(shapes), tractions))
        k_reference = omega / self.slowest_speed
        magnitude = np.abs(wavenumbers)
        propagating = (np.abs(wavenumbers.imag)
                       <= max(PROPAGATING_RTOL, self.loss) * magnitude + K_FLOOR * k_reference)
        forward = np.where(propagating, power > 0.0, wavenumbers.imag < 0.0)
        forward_index, backward_index = np.flatnonzero(forward), np.flatnonzero(~forward)
        if forward_index.size != size:
            raise RuntimeError(f'the SAFE modes at {omega / (2.0 * math.pi):.6g} Hz split {forward_index.size} forward '
                               f'/ {backward_index.size} backward of {2 * size} (a propagating mode at its cutoff?)')
        guided = forward_index[propagating[forward_index]]
        guided = guided[np.argsort(-np.abs(wavenumbers[guided].real), kind='stable')]
        decaying = forward_index[~propagating[forward_index]]
        decaying = decaying[np.argsort(np.abs(wavenumbers[decaying].imag), kind='stable')][:int(n_evanescent)]
        kept = np.concatenate([guided, decaying])
        cost = np.abs(wavenumbers[kept][:, None] + wavenumbers[backward_index][None, :])
        rows, columns = linear_sum_assignment(cost)
        partner = np.empty(kept.size, dtype=np.int64)
        partner[rows] = backward_index[columns]
        mismatch = cost[rows, columns] / (np.abs(wavenumbers[kept][rows]) + K_FLOOR * k_reference)
        if mismatch.size and float(mismatch.max()) > PAIR_RTOL:
            raise RuntimeError(f'a SAFE mode at {omega / (2.0 * math.pi):.6g} Hz has no backward partner -k (relative '
                               f'mismatch {float(mismatch.max()):.3g} > {PAIR_RTOL:g})')
        kept_wavenumbers = wavenumbers[kept].copy()
        clusters = (_clusters(kept_wavenumbers, guided.size, DEGENERATE_RTOL, K_FLOOR * k_reference)
                    + [[index] for index in range(guided.size, kept.size)])
        forward, backward = self._refined(omega, kept_wavenumbers, shapes[:, kept], shapes[:, partner], clusters)
        modes = _paired_modes(self, omega, kept_wavenumbers, forward, self.traction(forward, kept_wavenumbers),
                              backward, self.traction(backward, -kept_wavenumbers), guided.size, k_reference)
        return replace(modes, forward_basis=shapes[:, forward_index], backward_basis=shapes[:, backward_index],
                       forward_slots=np.searchsorted(forward_index, kept),
                       backward_slots=np.searchsorted(backward_index, partner))

    def _refined(self, omega, wavenumbers, forward, backward, clusters) -> tuple:
        """(forward, backward) (N, m) after REFINE_STEPS two-sided inverse iterations per cluster (module header);
        wavenumbers (m,) updated in place for single modes. A step whose solve is not finite (an exactly singular
        A(k)) keeps the vectors of the step before."""
        import scipy.linalg
        stiffness = self.k1 - (omega * omega) * self.mass
        coupling = 1j * (self.k2.T - self.k2)                                   # G
        forward = np.array(forward, dtype=np.complex128)
        backward = np.array(backward, dtype=np.complex128)
        for members in clusters:
            wavenumber = complex(np.mean(wavenumbers[members]))
            right, left = forward[:, members], backward[:, members]
            for _ in range(REFINE_STEPS):
                factor = scipy.linalg.lu_factor(stiffness + wavenumber * coupling + wavenumber ** 2 * self.k3,
                                                check_finite=False)
                new_right = scipy.linalg.lu_solve(factor, self.mass @ right, check_finite=False)
                new_left = scipy.linalg.lu_solve(factor, self.mass @ left, trans=1, check_finite=False)
                if not (np.all(np.isfinite(new_right)) and np.all(np.isfinite(new_left))):
                    break
                right = np.linalg.qr(new_right)[0]
                left = np.linalg.qr(new_left)[0]
                if len(members) == 1:   # two-sided Rayleigh: y^T (K0 + k G + k^2 K3) x = 0, the root nearest k
                    x, y = right[:, 0], left[:, 0]
                    roots = np.roots([y @ (self.k3 @ x), y @ (coupling @ x), y @ (stiffness @ x)])
                    if roots.size:
                        wavenumber = complex(roots[np.argmin(np.abs(roots - wavenumber))])
            forward[:, members], backward[:, members] = right, left
            if len(members) == 1:
                wavenumbers[members[0]] = wavenumber
        return forward, backward


@dataclass(frozen=True, eq=False)
class SectionModes:
    """Kept SAFE pairs at omega [rad/s] (module header), ranked: wavenumbers (m,) forward k [rad/m]; forward / backward
    (N, m) U_+ / U_- and forward_traction / backward_traction (N, m) T_+ / T_- with R(U_+n, U_-n) = 4 j / omega;
    n_propagating (the first n_propagating are propagating); power (m,) P of U_+ [W] (1 for lossless propagating
    modes); energy_velocity (m,) [m/s] (NaN for evanescent modes); biorthogonality max |R omega / 4 - j I| over the
    kept pairs; degenerate / near_degenerate: tuples of index tuples of (exactly / nearly) degenerate clusters;
    forward_basis / backward_basis (N, N): every forward / backward mode of the eig (unit norm, unrefined) with the kept
    pair j at column forward_slots[j] / backward_slots[j] (its refined, normalised vectors are forward / backward)."""
    omega: float
    wavenumbers: np.ndarray
    forward: np.ndarray
    backward: np.ndarray
    forward_traction: np.ndarray
    backward_traction: np.ndarray
    n_propagating: int
    power: np.ndarray
    energy_velocity: np.ndarray
    biorthogonality: float
    degenerate: tuple
    near_degenerate: tuple
    forward_basis: np.ndarray = None
    backward_basis: np.ndarray = None
    forward_slots: np.ndarray = None
    backward_slots: np.ndarray = None

    def reciprocity(self, vectors, tractions) -> np.ndarray:
        """(m, 2) complex (R(field, U_-n), R(field, U_+n)) of a field (U (N,), T (N,)) against every kept pair."""
        against_backward = vectors @ self.backward_traction - tractions @ self.backward
        against_forward = vectors @ self.forward_traction - tractions @ self.forward
        return np.stack([against_backward, against_forward], axis=1)

    def flip(self, index) -> None:
        """Negate pair `index` (U_+, U_-, T_+, T_-: R unchanged), for sign continuity across frequencies."""
        for array in (self.forward, self.backward, self.forward_traction, self.backward_traction):
            array[:, index] *= -1.0


def _clusters(wavenumbers, count, tolerance, floor) -> list:
    """Index lists of the first `count` (propagating, ranked) wavenumbers within tolerance |k| + floor of each other."""
    clusters, used = [], np.zeros(count, dtype=bool)
    for first in range(count):
        if used[first]:
            continue
        members = [index for index in range(first, count) if not used[index]
                   and abs(wavenumbers[index] - wavenumbers[first]) <= tolerance * abs(wavenumbers[first]) + floor]
        used[members] = True
        clusters.append(members)
    return clusters


def _phase_factor(vector, points, axis) -> complex:
    """e^{-j phi} making the reference entry of a mode real positive (module header: largest |U|, ties by component
    then the (u, v) coordinates)."""
    magnitude = np.abs(vector)
    candidates = np.flatnonzero(magnitude >= (1.0 - PHASE_TIE_RTOL) * magnitude.max())
    u, v = port_frame(axis)
    nodes = candidates // 3
    order = np.lexsort((points[nodes, v], points[nodes, u], candidates % 3))
    reference = vector[candidates[order[0]]]
    return complex(np.conj(reference) / abs(reference))


def _paired_modes(section, omega, wavenumbers, forward, forward_traction, backward, backward_traction, n_propagating,
                  k_reference) -> SectionModes:
    """Normalise the kept pairs (module header): degenerate cluster bases, the forward scale and phase, the backward
    partners from R; power, energy velocity and the bi-orthogonality check."""
    import scipy.linalg
    forward, forward_traction = forward.copy(), forward_traction.copy()
    backward, backward_traction = backward.copy(), backward_traction.copy()
    floor = K_FLOOR * k_reference
    count = wavenumbers.size
    clusters = (_clusters(wavenumbers, n_propagating, DEGENERATE_RTOL, floor)
                + [[index] for index in range(n_propagating, count)])
    degenerate = tuple(tuple(members) for members in clusters if len(members) > 1)
    near = tuple(tuple(members) for members in _clusters(wavenumbers, n_propagating, NEAR_DEGENERATE_RTOL, floor)
                 if len(members) > 1)
    unit = 4j / omega
    u_axis = port_frame(section.axis)[0]
    scalar_mass = section.mass[u_axis::3, u_axis::3]

    def pairing(members):
        shapes, tractions = forward[:, members], forward_traction[:, members]
        return shapes.T @ backward_traction[:, members] - tractions.T @ backward[:, members]   # R(F_i, B_j)

    for members in clusters:
        shapes, tractions = forward[:, members], forward_traction[:, members]
        if len(members) > 1 and not section.lossy and members[0] < n_propagating:
            cross = -0.25j * omega * (tractions.conj().T @ shapes - shapes.conj().T @ tractions)   # Hermitian power
            cross = 0.5 * (cross + cross.conj().T)
            content = shapes[u_axis::3].conj().T @ scalar_mass @ shapes[u_axis::3]
            content = 0.5 * (content + content.conj().T)
            try:
                _, basis = scipy.linalg.eigh(content, cross)    # cross-power orthonormal, ascending u content
            except np.linalg.LinAlgError:
                raise RuntimeError('a degenerate SAFE cluster has an indefinite cross power (a bug: lossless '
                                   'propagating modes carry positive power)') from None
            basis = basis[:, ::-1]
            forward[:, members], forward_traction[:, members] = shapes @ basis, tractions @ basis
        else:   # scale: |R| of the pair -> 4 / omega (|P| = 1 W for lossless propagating ones)
            current = pairing(members)
            scale = np.sqrt(4.0 / (omega * np.linalg.norm(current, axis=1)))
            forward[:, members] *= scale[None, :]
            forward_traction[:, members] *= scale[None, :]
        for index in members:
            phase = _phase_factor(forward[:, index], section.points, section.axis)
            forward[:, index] *= phase
            forward_traction[:, index] *= phase
        correction = unit * np.linalg.inv(pairing(members))       # R(F, B X) = unit I
        backward[:, members] = backward[:, members] @ correction
        backward_traction[:, members] = backward_traction[:, members] @ correction
    reciprocity = forward.T @ backward_traction - forward_traction.T @ backward
    biorthogonality = float(np.max(np.abs(reciprocity / unit - np.eye(count)))) if count else 0.0
    power = -0.5 * omega * np.imag(np.einsum('ij,ij->j', np.conj(forward), forward_traction))
    kinetic = 0.5 * omega * omega * np.real(np.einsum('ij,ij->j', np.conj(forward), section.mass @ forward))
    energy_velocity = np.full(count, np.nan)
    if n_propagating:
        energy_velocity[:n_propagating] = power[:n_propagating] / kinetic[:n_propagating]
    return SectionModes(omega=omega, wavenumbers=np.asarray(wavenumbers, dtype=np.complex128), forward=forward,
                        backward=backward, forward_traction=forward_traction, backward_traction=backward_traction,
                        n_propagating=int(n_propagating), power=power, energy_velocity=energy_velocity,
                        biorthogonality=biorthogonality, degenerate=degenerate, near_degenerate=near)
