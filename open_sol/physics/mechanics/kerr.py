"""Kerr (amplitude-dependent frequency) coefficients of the vibration modes of solid_mechanics_3d (tetrahedra): the
Green-Lagrange cubic and quartic strain-energy forms of the modes, their quadratic forces condensed statically on the
complement of the modes in play (per Bloch wavenumber), the rotating-wave averaged self / cross coefficients, the
energy-normalised shifts and the NLS gamma of travelling Bloch modes; the runtime and 'table' result of the
kerr_coefficients feature."""
# Model (perturbative, small amplitude, about the undeformed stress-free state). Strain E = eps(u) + eta(u, u),
# eta(a, b) = (grad a^T grad b + grad b^T grad a) / 4, energy 1/2 E : C : E = 1/2 eps:C:eps + U3 + U4 with U3(u) =
# int eps(u) : C : eta(u, u), U4(u) = Q(u, u, u, u) = 1/2 int eta(u, u) : C : eta(u, u). The quadratic force g(a, b)
# (the symmetric trilinear form c^T g(a, b) = int [eps(c):C:eta(a, b) + eps(a):C:eta(b, c) + eps(b):C:eta(a, c)]) is
# B^T C eta(a, b) + 1/2 [K_sigma(C eps(a)) b + K_sigma(C eps(b)) a]: per rule point the first-Piola-like tensor P =
# C eta(a, b) + 1/2 (grad b S(a) + grad a S(b)), S = C eps, element vector r_nk = sum_q w G_ni P_ki, scattered by
# bincount (fixed_pattern.scatter_add). Q(a, b, c, d) is the symmetrised quartic form (1/6 of the three pairings of
# eta : C : eta). Rule: tetrahedron_rule(4 (order - 1)) (exact for affine P2: eta : C : eta is degree 4); one pass over
# the solid elements (chunks of fem.assembly3d) computes every force and quartic value of the listed modes.
# Ansatz u = sum_i Re(A_i phi_i e^{j omega_i t}) (phi_i the solved mode: peak node |u| = 1 m, so |A_i| is the peak
# nodal displacement amplitude [m]; complex Bloch modes travel as e^{j(omega t - k x)}). Rotating-wave averaging of
# the Lagrangian; the quadratic force of each time channel c (frequency Omega_c, Bloch wavenumber q_c), F_c = 1/4 sum
# over the ordered mode pairs of that channel of g, is condensed through R(Omega, q): the static K(q)^-1 on the
# B-complement of the rigid motions of that q-space and of the modes in play there (bordered host SuperLU,
# band_dispersion.BorderedFactor), plus psi psi^H / (m (omega_psi^2 - Omega^2)) for each mode in play (a finite body:
# the listed modes; a Bloch cell: the listed modes whose wavenumber matches q, i.e. only at k = 0). The averaged
# potential c_ii |A_i|^4 + c_ij |A_i|^2 |A_j|^2 gives
#   c_ii = 3/8 Q(phi_i, phi_i, phi_i*, phi_i*) - 1/16 G_i^H R(2 w_i, 2 k_i) G_i - 1/8 D_i^H R(0, 0) D_i,
#   c_ij = 3/2 Q(phi_i, phi_i*, phi_j, phi_j*) - 1/4 D_i^H R(0, 0) D_j - 1/4 S^H R(w_i + w_j, k_i + k_j) S
#          - 1/4 X^H R(w_i - w_j, k_i - k_j) X,
# G_i = g(phi_i, phi_i), D_i = g(phi_i, phi_i*) (real), S = g(phi_i, phi_j), X = g(phi_i, phi_j*), and omega_i =
# omega_i0 (1 + kappa_ii |A_i|^2 + kappa_ij |A_j|^2) with kappa_ii = 4 c_ii / k_i, kappa_ij = 2 c_ij / k_i [1/m^2], k_i
# = omega_i^2 m_i, m_i = phi_i^H M phi_i (the drawn part / one cell). A single real mode reproduces the Duffing
# backbone (Nayfeh & Mook): its own mode in R gives -5 beta^2 / (12 k^2), the quartic and the static complement 3
# alpha_condensed / (8 k), alpha_condensed = 4 Q - 2 (Pi g)^T K^-1 (Pi g): the implicit condensation of duffing.py with
# the mode removed from the static complement (its bordered constraint), so kappa_11 equals duffing_coefficients'
# backbone_coefficient up to that fit's truncation. Static condensation (ICE-consistent) needs the complement well
# above the channel frequencies: inertia_ratio = max over the static responses w of the row of Omega^2 w^H M w / w^H K
# w (<< 1 valid; ~1 an unlisted mode near 2 omega, internal resonance).
# Counter-propagating twin of a travelling Bloch mode (partner -i): phi_j = phi_i* at -k, same omega; S = D_i, X =
# G_i, and with static R the cross coefficient is exactly twice the self one (kappa_X = 2 kappa_T, XPM = 2 SPM).
# Phase-sensitive terms (A_i^2 A_j*^2 + c.c.) survive the averaging only for equal frequencies and 2 (k_i - k_j) = 0
# modulo 2 pi / L: for the twin at 4 k L = 0 mod 2 pi, p = 3/8 Q(phi, phi, phi, phi) - 1/16 G^T R(2 w, 2 k) G - 1/8
# G^T R(0, 2 k) G (unconjugated), reported as phase_coefficient = 4 |p| / k_i [1/m^2], the largest extra relative
# shift per |A_j|^2 at the worst relative phase (0 where the term averages out; a uniform waveguide has p -> 0 by
# translation invariance, a discrete cell a residue). A standing wave of two equal twins B has Delta omega / omega = 3
# kappa_T B^2 at twice the energy per length: 3/2 the shift per stored energy of one travelling wave.
# Energies: time-averaged total energy of mode j at amplitude |A_j|: E_j = 1/2 omega_j^2 m_j |A_j|^2 (x 2 per mirror
# plane: the unfolded body; a Bloch cell: per unit length, / L). energy_coefficient = E_j / |A_j|^2 [J/m^2; Bloch
# J/m^3], shift_per_energy = d omega_i / d E_j = omega_i kappa_ij / energy_coefficient_j [rad/(s J); Bloch rad m/(s J)
# per energy per unit length]. NLS gamma (Agrawal convention, i dA/dz - beta2 / 2 d^2A/dT^2 + gamma |A|^2 A = 0, P =
# E_L |v_g| the power): at fixed frequency the wavenumber shifts by -Delta omega / v_g, so gamma_ij = -shift_per_energy
# / (|v_g,i| |v_g,j|) [1/(W m)]; hardening (kappa > 0) gives gamma < 0, bright solitons need gamma beta2 < 0
# (band_dispersion's gvd_beta2 of the same band).
# Refused: piezoelectric, elastic PML, mechanical_loss_factor (complex pencils), a pencil stiffness other than K (loads
# or initial stress with stress_stiffening / geometric_nonlinearity: the modes would not be about the undeformed
# state), more than one periodic axis, a counter-propagating twin at real phases (k L = 0, pi: it is the mode itself),
# a Bloch cell with 3 k L = 0 mod 2 pi, k L != 0 (the channel 2 k is the band's own -k: internal resonance), damped
# modes. Warned: degenerate listed pairs (their phase-sensitive terms are left out: NaN phase_coefficient), an
# in-play mode near a channel frequency (|1 - Omega^2 / omega^2| < INTERNAL_RESONANCE), a quadratic force with a share
# on the rigid motions of its q-space (dropped: RIGID_SHARE_WARNING).
# Cost: one pass over the solid elements, per distinct channel wavenumber (a finite body: one; a Bloch cell: 0 and 2 k)
# one host SuperLU of the bordered reduced K(q) and one solve per force vector.
import math

import numpy as np

TABLE_COLUMNS = ('resonance_number', 'partner', 'frequency', 'wavenumber', 'group_velocity', 'kerr_coefficient',
                 'shift_per_energy', 'gamma_nls', 'modal_mass', 'energy_coefficient', 'inertia_ratio',
                 'phase_coefficient')
_FINITE_UNITS = ('1', '1', 'Hz', 'rad/m', 'm/s', '1/m^2', 'rad/(s J)', '1/(W m)', 'kg', 'J/m^2', '1', '1/m^2')
_BLOCH_UNITS = ('1', '1', 'Hz', 'rad/m', 'm/s', '1/m^2', 'rad m/(s J)', '1/(W m)', 'kg', 'J/m^3', '1', '1/m^2')
DEGENERATE = 1e-6            # relative frequency gap of a degenerate pair
INTERNAL_RESONANCE = 0.1     # |1 - Omega^2 / omega^2| of an in-play mode below which the averaging is warned about
RIGID_SHARE_WARNING = 1e-3   # ||B R R^H F|| / ||F|| of a force on the rigid motions of its q-space
RIGID_TOLERANCE = 1e-8       # Rayleigh quotient of a rigid candidate / (max diag K / max diag M)
STIFFNESS_MATCH = 1e-10      # |K_pencil - K| / |K| of an undeformed pencil (geometric_nonlinearity, no load)
_KEY_STEPS = 2 ** 32         # q L / 2 pi modulo 1 resolved to this many steps (equal Bloch spaces)


def phase_key(wavenumber, period) -> int:
    """Integer key of q L modulo 2 pi (0 for a finite body: period None)."""
    if period is None:
        return 0
    turns = (float(wavenumber) * float(period) / (2.0 * math.pi)) % 1.0
    return int(round(turns * _KEY_STEPS)) % _KEY_STEPS


# ---- Green-Lagrange multilinear forms ----
def _strain_voigt(tensor) -> np.ndarray:
    """Engineering Voigt (..., 6) of a symmetric tensor (..., 3, 3) (xx, yy, zz, 2 yz, 2 xz, 2 xy)."""
    return np.stack([tensor[..., 0, 0], tensor[..., 1, 1], tensor[..., 2, 2], 2.0 * tensor[..., 1, 2],
                     2.0 * tensor[..., 0, 2], 2.0 * tensor[..., 0, 1]], axis=-1)


def _stress_tensor(voigt) -> np.ndarray:
    """Symmetric tensor (..., 3, 3) of a Voigt stress (..., 6) (fem.elasticity3d.VOIGT_PAIRS rows)."""
    from ...fem.elasticity3d import VOIGT_PAIRS
    tensor = np.empty(voigt.shape[:-1] + (3, 3), dtype=voigt.dtype)
    for row, (first, second) in enumerate(VOIGT_PAIRS):
        tensor[..., first, second] = voigt[..., row]
        tensor[..., second, first] = voigt[..., row]
    return tensor


def _quadratic_strain(first, second) -> np.ndarray:
    """Engineering Voigt eta(a, b) (m, q, 6) of displacement gradients H[k, j] = d u_k / d X_j (m, q, 3, 3)."""
    product = np.swapaxes(first, -1, -2) @ second
    return _strain_voigt(0.25 * (product + np.swapaxes(product, -1, -2)))


def quadratic_terms(solver, fields, pairs, quartets) -> tuple:
    """([g(a, b) full complex vector (3 n_dofs,) per pair], [Q(a, b, c, d) complex per quartet]) of the full
    displacement fields (n_fields of (3 n_dofs,)); a token (index, conjugate) names fields[index] or its conjugate
    (module header). One pass over the solid elements of the last assembly."""
    from ...fem.assembly3d import _rule_degree, _volume_weights, rule_chunks_3d
    from ...fem.elasticity3d import vector_dofs_3d
    from ...fem.elements3d import lagrange_basis_3d, piola_vectors_3d
    from ...fem.fixed_pattern import scatter_add
    dofs = solver.system.full
    material = solver._stiffness
    solid = solver.solid_elements
    if material is None or solid is None:
        raise ValueError(f'{solver._label()}: no assembled stiffness (kerr_coefficients needs an eigenfrequency solve)')
    material = np.asarray(material, dtype=np.float64)
    elements = np.flatnonzero(solid).astype(np.int64)
    nodal = [np.asarray(field, dtype=np.complex128).reshape(dofs.n_dofs, 3) for field in fields]
    used = sorted({token[0] for pair in pairs for token in pair}
                  | {token[0] for quartet in quartets for token in quartet})
    forces = [np.zeros(3 * dofs.n_dofs, dtype=np.complex128) for _ in pairs]
    totals = np.zeros(len(quartets), dtype=np.complex128)
    for chunk, geometry, rule in rule_chunks_3d(dofs, elements, _rule_degree(4 * (dofs.order - 1), None)):
        _, reference = lagrange_basis_3d(dofs.order, rule.points)
        gradients = piola_vectors_3d(reference, geometry)   # (m, q, n, 3)
        weights = _volume_weights(geometry, rule)            # (m, q)
        local = dofs.element_dofs[chunk]
        tensor = material[chunk]                             # (m, 6, 6)
        field_gradients = {index: np.einsum('mnk,mqnj->mqkj', nodal[index][local], gradients) for index in used}
        strains, stresses = {}, {}

        def gradient(token):
            values = field_gradients[token[0]]
            return np.conj(values) if token[1] else values

        def eta(first, second):
            key = (first, second) if first <= second else (second, first)
            if key not in strains:
                strains[key] = _quadratic_strain(gradient(key[0]), gradient(key[1]))
            return strains[key]

        def stress(token):   # S(a) = C eps(a), (m, q, 3, 3)
            if token not in stresses:
                values = gradient(token)
                small = _strain_voigt(0.5 * (values + np.swapaxes(values, -1, -2)))
                stresses[token] = _stress_tensor(np.einsum('mrs,mqs->mqr', tensor, small))
            return stresses[token]

        vector_dofs = vector_dofs_3d(local)
        for target, (first, second) in zip(forces, pairs):
            piola = (_stress_tensor(np.einsum('mrs,mqs->mqr', tensor, eta(first, second)))
                     + 0.5 * (gradient(second) @ stress(first) + gradient(first) @ stress(second)))
            element_vectors = np.einsum('mqni,mqki,mq->mnk', gradients, piola, weights)
            scatter_add(target, vector_dofs, element_vectors.reshape(len(chunk), -1))
        for index, (a, b, c, d) in enumerate(quartets):
            total = 0.0
            for left, right in (((a, b), (c, d)), ((a, c), (b, d)), ((a, d), (b, c))):
                total = total + np.einsum('mqr,mrs,mqs,mq->', eta(*left), tensor, eta(*right), weights)
            totals[index] += total / 6.0
    return forces, list(totals)


# ---- one Bloch wavenumber's reduced space ----
class _Space:
    """Reduced q-space: P(q), K(q) = P^H K P, B(q) = P^H M P, its rigid motions and modes in play (B-complement
    constraints of the bordered static factor), the reduced forces and static responses kept by name."""

    def __init__(self, problem, wavenumber):
        from ...fem.dofs import bloch_prolongation
        self.problem = problem
        self.wavenumber = float(wavenumber)
        phase = problem.phases(wavenumber)
        self.columns, prolongation = bloch_prolongation(problem.master, phase, problem.free)
        self.prolongation = prolongation
        self.adjoint = prolongation.conj().T.tocsr()
        self.stiffness = (self.adjoint @ problem.stiffness @ prolongation).tocsr()
        self.mass = (self.adjoint @ problem.mass @ prolongation).tocsr()
        self.real = not (np.iscomplexobj(self.stiffness.data) or np.iscomplexobj(self.mass.data))
        self.rigid = self._rigid_basis()
        key = phase_key(wavenumber, problem.period)
        # modes in play: (reduced psi, lambda, label) whose wavenumber matches this space (real in a real space: the
        # finite body's and the real-phase cell's modes, so its factor stays real)
        self.in_play = [(self._in_space(mode.full[self.columns]), mode.omega ** 2, mode.label) for mode in problem.play
                        if phase_key(mode.wavenumber, problem.period) == key]
        constraints = [self.rigid] + [psi[:, None] for psi, _, _ in self.in_play]
        constraint = np.concatenate(constraints, axis=1) if constraints else np.zeros((self.columns.size, 0))
        from .band_dispersion import BorderedFactor
        try:
            self.factor = BorderedFactor(self.stiffness, self.mass @ constraint,
                                         problem.solver.system.cell_order(prolongation))
        except RuntimeError as exc:
            raise ValueError(f'{problem.label}: the static stiffness at q = {self.wavenumber:.6g} rad/m is singular '
                             f'beyond its rigid motions ({exc}): a mechanism') from None
        self._clusters = self._play_clusters()
        self._reduced = {}
        self._responses = {}

    def _in_space(self, vector) -> np.ndarray:
        """vector, real in a real space (ValueError for a complex mode there)."""
        if not self.real or vector.size == 0:
            return vector if not self.real else np.ascontiguousarray(np.real(vector))
        if np.max(np.abs(vector.imag)) > 1e-12 * np.max(np.abs(vector.real)):
            raise ValueError(f'{self.problem.label}: a complex mode in the real space q = {self.wavenumber:.6g} rad/m')
        return np.ascontiguousarray(vector.real)

    def _rigid_basis(self) -> np.ndarray:
        """B-orthonormal reduced rigid motions of this q-space (n_r, r): the combinations of the six rigid candidates
        (restricted to the free masters) with Rayleigh quotient < RIGID_TOLERANCE x max diag K / max diag M."""
        candidates = self.problem.rigid_candidates[self.columns]   # (n_r, 6) float64
        gram = candidates.T @ (self.mass @ candidates)
        gram = 0.5 * (gram + gram.conj().T)
        values, vectors = np.linalg.eigh(gram)
        keep = values > 1e-12 * max(float(values.max()), 0.0)
        if not np.any(keep):
            return np.zeros((self.columns.size, 0))
        basis = candidates @ (vectors[:, keep] / np.sqrt(values[keep])[None, :])
        stiff = basis.conj().T @ (self.stiffness @ basis)
        stiff = 0.5 * (stiff + stiff.conj().T)
        energies, rotations = np.linalg.eigh(stiff)
        mass_diagonal = float(np.max(np.abs(self.mass.diagonal())))
        scale = float(np.max(np.abs(self.stiffness.diagonal()))) / mass_diagonal if mass_diagonal > 0.0 else 0.0
        rigid = basis @ rotations[:, energies < RIGID_TOLERANCE * scale]
        return self._in_space(rigid) if self.real else rigid

    def _play_clusters(self) -> list:
        """[(Psi (n_r, c), Gram^-1 (c, c), lambda)] of the in-play modes grouped by DEGENERATE frequency."""
        clusters = []
        for psi, eigenvalue, _ in self.in_play:
            for cluster in clusters:
                if abs(math.sqrt(eigenvalue) - math.sqrt(cluster[2])) <= DEGENERATE * math.sqrt(cluster[2]):
                    cluster[0].append(psi)
                    break
            else:
                clusters.append(([psi], None, eigenvalue))
        result = []
        for vectors, _, eigenvalue in clusters:
            block = np.stack(vectors, axis=1)
            gram = block.conj().T @ (self.mass @ block)
            result.append((block, np.linalg.inv(0.5 * (gram + gram.conj().T)), eigenvalue))
        return result

    def reduced(self, name) -> np.ndarray:
        """P(q)^H F of the named force (kept); warns once when it has a share on the rigid motions."""
        if name not in self._reduced:
            force = self.adjoint @ self.problem.force(name)
            if self.rigid.shape[1]:
                removed = (self.mass @ self.rigid) @ (self.rigid.conj().T @ force)
                norm = float(np.linalg.norm(force))
                share = float(np.linalg.norm(removed)) / norm if norm > 0.0 else 0.0
                if share > RIGID_SHARE_WARNING:
                    self.problem.warn(f'the quadratic force {self.problem.force_text(name)} has a share {share:.3g} on '
                                      f'the rigid motions at q = {self.wavenumber:.6g} rad/m, dropped (a free body: '
                                      'its second-order rigid motion is left out)')
            self._reduced[name] = force
        return self._reduced[name]

    def response(self, name) -> np.ndarray:
        """Static response K(q)^-1 on the constrained complement of the named force (kept)."""
        if name not in self._responses:
            self._responses[name] = self.factor.solve(self.reduced(name))
        return self._responses[name]

    def form(self, first, second, frequency) -> tuple:
        """(F_first^H R(Omega, q) F_second, inertia ratio of the static response of `second` at Omega)."""
        left = self.reduced(first)
        right = self.reduced(second)
        response = self.response(second)
        value = complex(np.vdot(left, response))
        squared = float(frequency) ** 2
        for block, inverse, eigenvalue in self._clusters:
            detuning = eigenvalue - squared
            if abs(detuning) < INTERNAL_RESONANCE * eigenvalue:
                self.problem.warn(f'a mode in play at {math.sqrt(eigenvalue) / (2.0 * math.pi):.6g} Hz lies near the '
                                  f'channel frequency {float(frequency) / (2.0 * math.pi):.6g} Hz of '
                                  f'{self.problem.force_text(second)} (internal resonance): the averaged '
                                  'coefficients do not hold there')
            if detuning == 0.0:
                return complex(math.nan, 0.0), math.nan
            value += complex(np.vdot(block.conj().T @ left, inverse @ (block.conj().T @ right))) / detuning
        ratio = 0.0
        if squared > 0.0:
            stiff = float(np.real(np.vdot(response, right)))
            heavy = float(np.real(np.vdot(response, self.mass @ response)))
            ratio = squared * heavy / stiff if stiff > 0.0 else (0.0 if heavy == 0.0 else math.inf)
        return value, ratio


class _Mode:
    """One mode of the Kerr problem: label (1-based resonance number, negative for a counter-propagating twin), full
    complex displacement (peak-normalised), omega [rad/s], wavenumber [rad/m] along the periodic axis, mass m = phi^H M
    phi [kg]."""
    __slots__ = ('label', 'full', 'omega', 'wavenumber', 'mass')

    def __init__(self, label, full, omega, wavenumber, mass):
        self.label, self.full, self.omega, self.wavenumber, self.mass = label, full, omega, wavenumber, mass


class KerrProblem:
    """The listed modes of one eigenfrequency solve with the operators, Bloch period and q-spaces of their Kerr
    coefficients (module header); rows() -> the table rows."""

    def __init__(self, solver, mode_numbers, counter_propagating, label):
        from .band_dispersion import crossings, modal_operators
        self.solver = solver
        self.label = label
        self.warnings = []
        stiffness, mass = modal_operators(solver, label, 'kerr_coefficients')
        system = solver.system
        operator = system.operator.tocsr()
        if stiffness is not operator and getattr(solver, 'prestressed', False):
            difference = abs(stiffness - operator).max() if stiffness.nnz or operator.nnz else 0.0
            if difference > STIFFNESS_MATCH * abs(operator).max():
                raise ValueError(f'{label}: kerr_coefficients are about the undeformed, stress-free state: the pencil '
                                 'stiffness differs from K (loads or initial stress with stress_stiffening / '
                                 'geometric_nonlinearity); remove them or the prestress settings')
        self.stiffness, self.mass = operator, mass
        self.free = np.asarray(system.free, dtype=bool)
        n_vector = self.free.size
        bloch = system.bloch
        self.axis = None
        self.period = None
        self.counts = None
        cell_wavenumber = 0.0
        if bloch is None:
            self.master = np.arange(n_vector, dtype=np.int64)
        else:
            periodic = [axis for axis in range(3) if bloch.periodic[axis]]
            if len(periodic) != 1:
                raise ValueError(f'{label}: kerr_coefficients needs a Bloch cell with one periodic axis (a waveguide '
                                 f'cell), got {len(periodic)}')
            self.axis = periodic[0]
            self.counts, self.period = crossings(system, self.axis)
            if not np.all(np.isin(self.counts, (0.0, 1.0))):
                raise ValueError(f'{label}: kerr_coefficients: Bloch images crossing more than one period')
            self.master = bloch.vector_masters()[0]
            cell_wavenumber = float(bloch.wavenumbers[self.axis])
            turns = cell_wavenumber * self.period / math.pi
            real_phase = phase_key(2.0 * cell_wavenumber, self.period) == 0   # k L = 0 or pi modulo 2 pi
            if not real_phase and phase_key(3.0 * cell_wavenumber, self.period) == 0:
                raise ValueError(f'{label}: kerr_coefficients: 3 k L = 0 modulo 2 pi (k L = {turns:.6g} pi): the '
                                 "second-harmonic channel 2 k is the band's own -k (internal resonance)")
            if counter_propagating and real_phase:
                raise ValueError(f'{label}: kerr_coefficients: counter_propagating needs a travelling mode; at k L = '
                                 f'{turns:.6g} pi the modes are real (standing) and the twin is the mode itself')
        self.cell_wavenumber = cell_wavenumber
        resonances = list(solver.eigen_solve.resonances)
        numbers = [int(number) for number in mode_numbers]
        if not numbers or len(set(numbers)) != len(numbers):
            raise ValueError(f'{label}: kerr_coefficients needs distinct mode numbers, got {numbers}')
        beyond = [number for number in numbers if not 1 <= number <= len(resonances)]
        if beyond:
            raise ValueError(f'{label}: kerr_coefficients: mode(s) {beyond} not among the {len(resonances)} '
                             'resonances of the solve')
        self.modes = []
        for number in numbers:
            resonance = resonances[number - 1]
            if resonance.frequency_imag:
                raise ValueError(f'{label}: kerr_coefficients needs undamped modes; resonance {number} is complex')
            full = np.asarray(resonance.displacement).astype(np.complex128)
            modal_mass = float(np.real(np.vdot(full, mass @ full)))
            if not (modal_mass > 0.0 and resonance.omega > 0.0):
                raise ValueError(f'{label}: kerr_coefficients: resonance {number} has no mass or no frequency')
            self.modes.append(_Mode(number, full, float(resonance.omega), cell_wavenumber, modal_mass))
        self.play = list(self.modes)
        if counter_propagating:   # the twins phi* at -k are modes of the same cell at -k (in play at -k)
            self.play += [self.twin(mode) for mode in self.modes]
        points = system.full.dof_points()
        centre = points.mean(axis=0)
        relative = points - centre
        candidates = np.zeros((points.shape[0], 3, 6))
        for component in range(3):
            candidates[:, component, component] = 1.0
        for axis in range(3):   # rotation about axis: e_axis x r
            rotation = np.cross(np.eye(3)[axis][None, :], relative)
            candidates[:, :, 3 + axis] = rotation
        self.rigid_candidates = candidates.reshape(n_vector, 6)
        self._spaces = {}
        self._forces = {}
        self._force_texts = {}

    @staticmethod
    def twin(mode) -> _Mode:
        """Counter-propagating twin phi* at -k of a travelling mode (label -number)."""
        return _Mode(-mode.label, np.conj(mode.full), mode.omega, -mode.wavenumber, mode.mass)

    def warn(self, text) -> None:
        if text not in self.warnings:
            self.warnings.append(text)

    def phases(self, wavenumber) -> np.ndarray:
        """Phase per vector unknown of the Bloch space q (e^{-j q L} on the images; 1 for a finite body), real at
        real steps as fem.dofs.bloch_master_map."""
        if self.counts is None:
            return np.ones(self.free.size)
        step = complex(np.exp(-1j * float(wavenumber) * self.period))
        if abs(step.imag) <= 1e-15:
            step = complex(np.sign(step.real), 0.0)
        return np.where(self.counts == 0.0, 1.0 + 0.0j, step)

    def space(self, wavenumber) -> _Space:
        key = phase_key(wavenumber, self.period)
        if key not in self._spaces:
            self._spaces[key] = _Space(self, wavenumber)
        return self._spaces[key]

    def force(self, name) -> np.ndarray:
        """Full quadratic force of a name ('conj', inner) = the conjugate of inner."""
        if name[0] == 'conj':
            return np.conj(self._forces[name[1]])
        return self._forces[name]

    def force_text(self, name) -> str:
        inner = name[1] if name[0] == 'conj' else name
        text = self._force_texts.get(inner, str(inner))
        return f'conj({text})' if name[0] == 'conj' else text

    def rows(self, cross_terms, counter_propagating, unfold) -> list:
        """Table rows (TABLE_COLUMNS) of the listed modes (module header)."""
        modes = self.modes
        count = len(modes)
        own = [(index, False) for index in range(count)]
        conj = [(index, True) for index in range(count)]
        pairs, names = [], []
        for index in range(count):
            pairs += [(own[index], own[index]), (own[index], conj[index])]
            names += [('G', index), ('D', index)]
            self._force_texts[('G', index)] = f'g(phi_{modes[index].label}, phi_{modes[index].label})'
            self._force_texts[('D', index)] = f'g(phi_{modes[index].label}, phi_{modes[index].label}*)'
        crossed = [(first, second) for first in range(count) for second in range(first + 1, count)] if cross_terms \
            else []
        for first, second in crossed:
            pairs += [(own[first], own[second]), (own[first], conj[second])]
            names += [('S', first, second), ('X', first, second)]
            self._force_texts[('S', first, second)] = f'g(phi_{modes[first].label}, phi_{modes[second].label})'
            self._force_texts[('X', first, second)] = f'g(phi_{modes[first].label}, phi_{modes[second].label}*)'
        quartets = [(own[index], own[index], conj[index], conj[index]) for index in range(count)]
        quartets += [(own[first], conj[first], own[second], conj[second]) for first, second in crossed]
        twin_quartets = len(quartets)
        if counter_propagating:
            quartets += [(own[index], conj[index], conj[index], own[index]) for index in range(count)]
            quartets += [(own[index], own[index], own[index], own[index]) for index in range(count)]
        forces, quartic = quadratic_terms(self.solver, [mode.full for mode in modes], pairs, quartets)
        self._forces = dict(zip(names, forces))
        stiffness = [mode.omega ** 2 * mode.mass for mode in modes]
        velocities = [math.nan] * count
        if self.axis is not None:
            from .band_dispersion import group_velocities
            velocities = group_velocities(self.solver, self.axis, [mode.full for mode in modes])
        per_length = self.period if self.period is not None else None

        def energy(mode) -> float:   # E_j / |A_j|^2: the unfolded body, per unit length in a Bloch cell
            value = 0.5 * mode.omega ** 2 * mode.mass * unfold
            return value / per_length if per_length is not None else value

        def form(first, second, frequency, wavenumber) -> tuple:
            return self.space(wavenumber).form(first, second, frequency)

        def real(value, what) -> float:
            size = max(abs(value.real), 1e-300)
            if abs(value.imag) > 1e-8 * size and math.isfinite(value.real):
                self.warn(f'{what} has a relative imaginary part {abs(value.imag) / size:.3g} (round-off '
                          'expected: a non-Hermitian operator?)')
            return float(value.real)

        self_rows = {}
        for index, mode in enumerate(modes):
            omega, wavenumber = mode.omega, mode.wavenumber
            harmonic, harmonic_ratio = form(('G', index), ('G', index), 2.0 * omega, 2.0 * wavenumber)
            static, _ = form(('D', index), ('D', index), 0.0, 0.0)
            coefficient = real(0.375 * quartic[index] - harmonic / 16.0 - static / 8.0, f'c_{mode.label}{mode.label}')
            self_rows[index] = (4.0 * coefficient / stiffness[index], harmonic_ratio)
        pair_rows = {}
        for position, (first, second) in enumerate(crossed):
            mode_i, mode_j = modes[first], modes[second]
            static, _ = form(('D', first), ('D', second), 0.0, 0.0)
            summed, summed_ratio = form(('S', first, second), ('S', first, second), mode_i.omega + mode_j.omega,
                                        mode_i.wavenumber + mode_j.wavenumber)
            beat, beat_ratio = form(('X', first, second), ('X', first, second), mode_i.omega - mode_j.omega,
                                    mode_i.wavenumber - mode_j.wavenumber)
            coefficient = real(1.5 * quartic[count + position] - 0.25 * (static + summed + beat),
                               f'c_{mode_i.label}{mode_j.label}')
            degenerate = abs(mode_i.omega - mode_j.omega) <= DEGENERATE * mode_i.omega
            if degenerate:
                self.warn(f'resonances {mode_i.label} and {mode_j.label} are degenerate: their phase-sensitive terms '
                          '(A_i^2 A_j*^2, |A_i|^2 A_i A_j*) are left out of the averaged coefficients (NaN '
                          'phase_coefficient)')
            pair_rows[(first, second)] = (coefficient, max(summed_ratio, beat_ratio), degenerate)
        twin_rows = {}
        if counter_propagating:
            for index, mode in enumerate(modes):
                omega, wavenumber = mode.omega, mode.wavenumber
                static, _ = form(('D', index), ('D', index), 0.0, 0.0)
                summed, summed_ratio = form(('D', index), ('D', index), 2.0 * omega, 0.0)
                beat, _ = form(('G', index), ('G', index), 0.0, 2.0 * wavenumber)
                coefficient = real(1.5 * quartic[twin_quartets + index] - 0.25 * (static + summed + beat),
                                   f'c_{mode.label},-{mode.label}')
                phase = 0.0
                if phase_key(4.0 * wavenumber, self.period) == 0:
                    harmonic, _ = form(('conj', ('G', index)), ('G', index), 2.0 * omega, 2.0 * wavenumber)
                    beat_phase, _ = form(('conj', ('G', index)), ('G', index), 0.0, 2.0 * wavenumber)
                    sensitive = 0.375 * quartic[twin_quartets + count + index] - harmonic / 16.0 - beat_phase / 8.0
                    phase = 4.0 * abs(sensitive) / stiffness[index]
                twin_rows[index] = (2.0 * coefficient / stiffness[index], summed_ratio, phase)

        rows = []
        for index, mode in enumerate(modes):
            def row(partner_label, partner, kappa, ratio, phase, partner_velocity):
                shift = mode.omega * kappa / energy(partner)
                gamma = math.nan
                if self.axis is not None and velocities[index] != 0.0 and partner_velocity != 0.0:
                    gamma = -shift / (abs(velocities[index]) * abs(partner_velocity))
                return [mode.label, partner_label, mode.omega / (2.0 * math.pi), mode.wavenumber, velocities[index],
                        kappa, shift, gamma, mode.mass, energy(partner), ratio, phase]

            kappa, ratio = self_rows[index]
            rows.append(row(mode.label, mode, kappa, ratio, 0.0, velocities[index]))
            if counter_propagating:
                kappa, ratio, phase = twin_rows[index]
                rows.append(row(-mode.label, self.twin(mode), kappa, ratio, phase, -velocities[index]))
            for other in range(count):
                if other == index or not cross_terms:
                    continue
                key = (index, other) if index < other else (other, index)
                coefficient, ratio, degenerate = pair_rows[key]
                rows.append(row(modes[other].label, modes[other], 2.0 * coefficient / stiffness[index], ratio,
                                math.nan if degenerate else 0.0, velocities[other]))
        return rows


class KerrCoefficients:
    """Runtime of one kerr_coefficients feature: the listed mode numbers (1-based), cross_terms (rows of every ordered
    pair), counter_propagating (rows of each mode with its twin phi* at -k: Bloch cells), the unfold factor (2 per
    model mirror plane) and the rows of the last eigenfrequency solve (evaluated on the first result read, kept while
    that solve is the solver's)."""

    def __init__(self, name, mode_numbers, cross_terms=True, counter_propagating=False, unfold=1.0):
        self.name = name
        self.mode_numbers = [int(number) for number in mode_numbers]
        self.cross_terms = bool(cross_terms)
        self.counter_propagating = bool(counter_propagating)
        self.unfold = float(unfold)
        self._kept = None   # (ModalSolve, rows, warnings, bloch)

    def rows(self, solver) -> tuple:
        """(rows, warnings, Bloch cell) of solver.eigen_solve (cached per solve)."""
        solve = getattr(solver, 'eigen_solve', None)
        if self._kept is not None and self._kept[0] is solve:
            return self._kept[1:]
        label = f"{solver._label()} kerr_coefficients '{self.name}'"
        if self.counter_propagating and solver.system.bloch is None:
            raise ValueError(f'{label}: counter_propagating needs a Bloch cell (a periodic axis)')
        problem = KerrProblem(solver, self.mode_numbers, self.counter_propagating, label)
        rows = problem.rows(self.cross_terms, self.counter_propagating, self.unfold)
        self._kept = (solve, rows, list(problem.warnings), problem.axis is not None)
        return self._kept[1:]

    def table(self, solver) -> dict:
        """'table' result (TABLE_COLUMNS) with the extras axis (None for a finite body), period [m], unfold,
        warnings and selected_resonance."""
        rows, warnings, bloch = self.rows(solver)
        axis, period = None, None
        if bloch:
            cell = solver.system.bloch
            axis = next(index for index in range(3) if cell.periodic[index])
            bounds = solver.system.full.mesh.bounds
            period = float(bounds[3 + axis] - bounds[axis])
        return {'kind': 'table', 'columns': list(TABLE_COLUMNS),
                'units': list(_BLOCH_UNITS if bloch else _FINITE_UNITS), 'rows': rows,
                'axis': None if axis is None else 'xyz'[axis], 'period': period, 'unfold': self.unfold,
                'warnings': list(warnings), 'selected_resonance': getattr(solver, 'selected_resonance', None)}
