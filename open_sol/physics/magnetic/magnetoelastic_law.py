"""MagnetoelasticLaw: one Helmholtz energy psi(eps, B) per item for magnetostriction, its inverse (Villari) effect and
saturation, with stress, field and consistent tangents up to the third derivative (the second-order mixing source);
isotropic or cubic magnetostriction in a rotated crystal, any 6 x 6 stiffness; the plane strain / plane stress /
axisymmetric reductions of its tensors.

Energy (float64, xp = numpy or cupy, every function vectorised over n items):
    psi(eps, B) = 1/2 (eps - eps_m(B)) . C (eps - eps_m(B)) + |B|^2 / (2 mu0) - Ms int_0^|B| f(b) db
- Voigt order xx, yy, zz, yz, xz, xy with ENGINEERING shear strains (eps_4 = 2 eps_yz), so sigma . eps is the energy
  product without factors; stresses are plain tensor components. B, H (n, 3) in model axes; 2D callers pad
  (B_z = 0, the out-of-plane / hoop strain in slot zz).
- Magnetisation m = M / Ms = f(|B|) B / |B| with Ms = J_s / mu0 and the curve f: 'tanh' f = tanh(a |B|) (smooth,
  saturating, H(B) strictly monotonic: dH/dB >= 1 / (mu0 mu_r) along B) or 'linear' f = a |B| (no saturation: the
  quadratic law of physics/magnetic/magnetoelastic.py), a = (mu_r - 1) / (mu_r J_s) so that H = B / (mu0 mu_r) for
  small fields of the unstressed material (mu_r = `relative_permeability`, the initial slope).
- Free strain eps_m,k = m . Q_k . m: in crystal axes eps_ii = 3/2 lambda_100 (m_i^2 - |m|^2 / 3), engineering
  eps_ij = 3 lambda_111 m_i m_j (i != j); lambda_100 = lambda_111 = lambda_s is the isotropic law
  3/2 lambda_s (m m - |m|^2 / 3 I). Q rotated into model axes by `rotation` (crystal -> model, v_model = R v_crystal).
- stress = dpsi/deps = C (eps - eps_m), field H = dpsi/dB = B / mu0 - Ms m - (d eps_m / dB)^T stress: the stress acts on
  the magnetic response through the same energy (Villari effect, stress-induced anisotropy), so the tangents are one
  symmetric Hessian [[C, G], [G^T, N]] with G = dsigma/dB = (dH/deps)^T.
- second_order: the third derivative of psi contracted with two first-order perturbations (bilinear, no conjugation,
  no factor 1/2): psi_eps eps eps and psi_eps eps B vanish (C is constant), so sigma2 = psi_eps BB : B1 B2 and
  H2 = psi_B eps B : (eps1 B2 + eps2 B1) + psi_BBB : B1 B2. A product a1 cos(w1 t) a2 cos(w2 t) drives sum and
  difference frequencies with half of it each: the caller applies the 1/2 of the quadratic term and of the cosine
  product.
- N = dH/dB is positive definite while the material is magnetically stable; a large stress against lambda (compression
  with lambda > 0) can make it indefinite (the magnetisation would turn across the stress): callers solving with it
  check (`unstable_items`).
- Reductions (`reduce_2d`): 2D tensors in the order (xx, yy, zz, xy) with zz the out-of-plane strain (plane strain: 0)
  or the hoop strain (axisymmetric: x = r, y = z), B in-plane (x, y) / (r, z). Plane stress condenses sigma_zz =
  sigma_yz = sigma_xz = 0 (its zz row and column are 0); plane strain and axisymmetric hold eps_yz = eps_xz = 0 and
  B_z = 0. Axisymmetric needs a law symmetric about the axis (`isotropic`; the callers refuse a cubic one,
  overridable: its axes then follow r, z, phi)."""
import math
from dataclasses import dataclass, field as dataclass_field

import numpy as np

from ...core.backend import array_module_of
from ...core.constants import MU0

CURVES = ('tanh', 'linear')
PLANE_STRAIN, PLANE_STRESS, AXISYMMETRIC = 'plane_strain', 'plane_stress', 'axisymmetric'
REDUCTIONS = (PLANE_STRAIN, PLANE_STRESS, AXISYMMETRIC)
VOIGT_PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))   # Voigt index -> tensor pair (crystal_tensors order)
IN_PLANE_2D = (0, 1, 2, 5)          # full Voigt rows of the 2D order (xx, yy, zz, xy)
CONDENSED_2D = (2, 3, 4)            # plane stress: sigma_zz = sigma_yz = sigma_xz = 0
SERIES_LIMIT = 0.01                 # (a |B|)^2 below which the tanh curve terms use their Taylor series
# tanh(x) / x = sum c_k x^(2k)
_TANH_SERIES = (1.0, -1.0 / 3.0, 2.0 / 15.0, -17.0 / 315.0, 62.0 / 2835.0, -1382.0 / 155925.0, 21844.0 / 6081075.0,
                -929569.0 / 638512875.0)
_ROTATION_TOLERANCE = 1e-9
_STIFFNESS_TOLERANCE = 1e-9         # smallest / largest eigenvalue of a positive definite stiffness


# ---- builders ----
def isotropic_stiffness(youngs_modulus, poisson_ratio) -> np.ndarray:
    """(6, 6) isotropic Voigt stiffness [Pa] (engineering shear: c44 = G)."""
    young, poisson = float(youngs_modulus), float(poisson_ratio)
    if not (young > 0.0 and -1.0 < poisson < 0.5):
        raise ValueError(f'isotropic stiffness needs youngs_modulus > 0 and -1 < poisson_ratio < 0.5, got {young}, '
                         f'{poisson}')
    lame = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    shear = young / (2.0 * (1.0 + poisson))
    stiffness = np.zeros((6, 6))
    stiffness[:3, :3] = lame
    stiffness[[0, 1, 2], [0, 1, 2]] += 2.0 * shear
    stiffness[[3, 4, 5], [3, 4, 5]] = shear
    return stiffness


def cubic_stiffness(c11, c12, c44) -> np.ndarray:
    """(6, 6) cubic Voigt stiffness [Pa] in crystal axes."""
    stiffness = np.zeros((6, 6))
    stiffness[:3, :3] = float(c12)
    stiffness[[0, 1, 2], [0, 1, 2]] = float(c11)
    stiffness[[3, 4, 5], [3, 4, 5]] = float(c44)
    return stiffness


def euler_rotation(phi, theta, psi) -> np.ndarray:
    """(3, 3) rotation crystal -> model of z-x-z Euler angles [deg]: R = Rz(phi) Rx(theta) Rz(psi) (active; the
    transpose of Bunge's orientation matrix g of (phi1, Phi, phi2) = (phi, theta, psi); physics.nlfd.tensors uses the
    same)."""
    def about_z(angle):
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    c, s = math.cos(math.radians(theta)), math.sin(math.radians(theta))
    about_x = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    return about_z(phi) @ about_x @ about_z(psi)


def bond_matrix(rotation) -> np.ndarray:
    """(6, 6) Bond stress matrix M of a rotation R (sigma'_ij = R_ia R_jb sigma_ab: sigma'_I = M_IJ sigma_J, and
    C' = M C M^T for engineering-shear strains)."""
    rotation = np.asarray(rotation, dtype=np.float64)
    bond = np.zeros((6, 6))
    for row, (i, j) in enumerate(VOIGT_PAIRS):
        for column, (k, l) in enumerate(VOIGT_PAIRS):
            bond[row, column] = rotation[i, k] * rotation[j, l]
            if k != l:
                bond[row, column] += rotation[i, l] * rotation[j, k]
    return bond


def rotate_stiffness(stiffness, rotation) -> np.ndarray:
    """Crystal-axes (6, 6) stiffness in model axes (rotation crystal -> model)."""
    bond = bond_matrix(rotation)
    return bond @ np.asarray(stiffness, dtype=np.float64) @ bond.T


def law_from_params(*, saturation_polarization, relative_permeability, magnetostriction=None, lambda_100=None,
                    lambda_111=None, stiffness=None, crystal_stiffness=None, youngs_modulus=None, poisson_ratio=None,
                    rotation=None, euler_deg=None, curve='tanh'):
    """MagnetoelasticLaw from named parameters: magnetostriction (isotropic lambda_s) or lambda_100 / lambda_111;
    exactly one stiffness source: `stiffness` (6, 6) in MODEL axes, `crystal_stiffness` (6, 6) in crystal axes
    (rotated here) or youngs_modulus / poisson_ratio (isotropic); the crystal orientation as `rotation` (3, 3) crystal
    -> model or `euler_deg` (phi, theta, psi) (euler_rotation), default the identity."""
    if magnetostriction is not None:
        if lambda_100 is not None or lambda_111 is not None:
            raise ValueError('give magnetostriction (isotropic) or lambda_100 / lambda_111, not both')
        lambda_100 = lambda_111 = magnetostriction
    if lambda_100 is None or lambda_111 is None:
        raise ValueError('the magneto-elastic law needs magnetostriction or both lambda_100 and lambda_111')
    if rotation is not None and euler_deg is not None:
        raise ValueError('give rotation or euler_deg, not both')
    rotation = (euler_rotation(*euler_deg) if euler_deg is not None
                else np.eye(3) if rotation is None else np.asarray(rotation, dtype=np.float64))
    sources = [source for source in (stiffness, crystal_stiffness, youngs_modulus) if source is not None]
    if len(sources) != 1:
        raise ValueError('give exactly one of stiffness (model axes), crystal_stiffness or youngs_modulus / '
                         'poisson_ratio')
    if youngs_modulus is not None:
        if poisson_ratio is None:
            raise ValueError('youngs_modulus needs poisson_ratio')
        stiffness = isotropic_stiffness(youngs_modulus, poisson_ratio)
    elif crystal_stiffness is not None:
        stiffness = rotate_stiffness(crystal_stiffness, rotation)
    return MagnetoelasticLaw(np.array(stiffness, dtype=np.float64), float(lambda_100), float(lambda_111),
                             float(saturation_polarization), float(relative_permeability), rotation, curve)


# ---- the law ----
@dataclass(frozen=True, eq=False)
class MagnetoelasticLaw:
    """Magneto-elastic energy of one material (module header): stiffness (6, 6) [Pa] in model axes, lambda_100 /
    lambda_111 [1], saturation_polarization J_s [T], relative_permeability mu_r [1] (initial slope of the curve),
    rotation (3, 3) crystal -> model, curve 'tanh' | 'linear'. Methods take eps (n, 6) and B (n, 3) of one array
    module and return float64 arrays of it."""
    stiffness: np.ndarray
    lambda_100: float
    lambda_111: float
    saturation_polarization: float
    relative_permeability: float
    rotation: np.ndarray = dataclass_field(default_factory=lambda: np.eye(3))
    curve: str = 'tanh'
    _cache: dict = dataclass_field(default_factory=dict, repr=False)

    def __post_init__(self):
        stiffness = np.array(self.stiffness, dtype=np.float64)
        rotation = np.array(self.rotation, dtype=np.float64)
        if stiffness.shape != (6, 6) or not np.all(np.isfinite(stiffness)):
            raise ValueError(f'magneto-elastic law: stiffness must be a finite (6, 6) matrix, got {stiffness.shape}')
        if not np.allclose(stiffness, stiffness.T, rtol=1e-12, atol=1e-12 * float(np.abs(stiffness).max())):
            raise ValueError('magneto-elastic law: stiffness must be symmetric')
        eigenvalues = np.linalg.eigvalsh(stiffness)
        if not eigenvalues[0] > _STIFFNESS_TOLERANCE * eigenvalues[-1]:
            raise ValueError(f'magneto-elastic law: stiffness is not positive definite (eigenvalues {eigenvalues})')
        if (rotation.shape != (3, 3) or np.abs(rotation.T @ rotation - np.eye(3)).max() > _ROTATION_TOLERANCE
                or np.linalg.det(rotation) < 0.0):
            raise ValueError('magneto-elastic law: rotation must be a proper (3, 3) rotation matrix (R^T R = I, det +1)')
        if not (self.saturation_polarization > 0.0 and math.isfinite(self.saturation_polarization)):
            raise ValueError(f'magneto-elastic law: saturation_polarization must be > 0, got '
                             f'{self.saturation_polarization}')
        if not (self.relative_permeability >= 1.0 and math.isfinite(self.relative_permeability)):
            raise ValueError(f'magneto-elastic law: relative_permeability must be >= 1, got {self.relative_permeability}')
        if not (math.isfinite(self.lambda_100) and math.isfinite(self.lambda_111)):
            raise ValueError('magneto-elastic law: lambda_100 and lambda_111 must be finite')
        if self.curve not in CURVES:
            raise ValueError(f"magneto-elastic law: curve must be one of {CURVES}, got {self.curve!r}")
        object.__setattr__(self, 'stiffness', stiffness)
        object.__setattr__(self, 'rotation', rotation)
        object.__setattr__(self, '_quadratic', _model_quadratic_forms(self.lambda_100, self.lambda_111, rotation))

    # ---- derived constants ----
    @property
    def saturation_magnetization(self) -> float:
        """Ms = J_s / mu0 [A/m]."""
        return self.saturation_polarization / MU0

    @property
    def slope(self) -> float:
        """a = (mu_r - 1) / (mu_r J_s) [1/T]: m = f(a |B|)."""
        return (self.relative_permeability - 1.0) / (self.relative_permeability * self.saturation_polarization)

    @property
    def quadratic_forms(self) -> np.ndarray:
        """(6, 3, 3) host Q_k in model axes: eps_m,k = m . Q_k . m (read-only)."""
        return self._quadratic

    @property
    def isotropic(self) -> bool:
        """True when the energy is invariant under every rotation (lambda_100 = lambda_111 and an isotropic C)."""
        stiffness = self.stiffness
        scale = float(np.abs(stiffness).max())
        lame, shear = stiffness[0, 1], stiffness[3, 3]
        return (math.isclose(self.lambda_100, self.lambda_111, rel_tol=1e-12, abs_tol=0.0)
                and np.abs(stiffness - isotropic_matrix(lame, shear)).max() <= 1e-12 * scale)

    def _constants(self, xp):
        """(stiffness, Q) on the array module xp (cached)."""
        kept = self._cache.get(xp)
        if kept is None:
            kept = self._cache[xp] = (xp.asarray(self.stiffness), xp.asarray(self._quadratic))
        return kept

    # ---- curve ----
    def _curve_terms(self, xp, squared, order):
        """(g, g', g'', g''') of m = g(s) B as functions of s = |B|^2 (up to `order` derivatives; None above)."""
        a = self.slope
        terms = [None] * 4
        if self.curve == 'linear' or a == 0.0:
            terms[0] = xp.full(squared.shape, a)
            for k in range(1, order + 1):
                terms[k] = xp.zeros(squared.shape)
            return terms
        u = (a * a) * squared
        phi = _tanh_ratio_terms(xp, u, order)
        for k in range(order + 1):
            terms[k] = a ** (2 * k + 1) * phi[k]
        return terms

    def _curve_energy(self, xp, squared):
        """int_0^|B| f(b) db per item."""
        a = self.slope
        if a == 0.0:
            return xp.zeros(squared.shape)
        if self.curve == 'linear':
            return 0.5 * a * squared
        x = a * xp.sqrt(squared)
        return (x + xp.log1p(xp.exp(-2.0 * x)) - math.log(2.0)) / a   # ln cosh(x) / a, overflow-free

    def _state(self, B, order):
        """(xp, B float64, m, J = dm/dB, K = d2m/dB2 (order >= 2), g-terms) of an (n, 3) B."""
        xp = array_module_of(B)
        B = xp.asarray(B, dtype=np.float64)
        _check_columns(B, 3, 'B')
        squared = xp.einsum('ni,ni->n', B, B)
        g = self._curve_terms(xp, squared, max(order, 1))
        m = g[0][:, None] * B
        identity = xp.eye(3)
        J = g[0][:, None, None] * identity + 2.0 * g[1][:, None, None] * B[:, :, None] * B[:, None, :]
        K = None
        if order >= 2:
            K = 2.0 * g[1][:, None, None, None] * (identity[None, :, :, None] * B[:, None, None, :]
                                                    + identity[None, :, None, :] * B[:, None, :, None]
                                                    + identity[None, None, :, :] * B[:, :, None, None])
            K = K + 4.0 * g[2][:, None, None, None] * xp.einsum('ni,nj,nl->nijl', B, B, B)
        return xp, B, m, J, K, g

    # ---- API ----
    def magnetization(self, B):
        """(n, 3) m = M / Ms of the curve alone (|m| <= 1 for 'tanh')."""
        return self._state(B, 0)[2]

    def free_strain(self, B):
        """(n, 6) eps_m(B) (engineering shear)."""
        xp, _, m, _, _, _ = self._state(B, 0)
        _, Q = self._constants(xp)
        return xp.einsum('kpq,np,nq->nk', Q, m, m)

    def _elastic_strain(self, xp, eps, m):
        eps = xp.asarray(eps, dtype=np.float64)
        _check_columns(eps, 6, 'eps')
        _, Q = self._constants(xp)
        return eps - xp.einsum('kpq,np,nq->nk', Q, m, m)

    def energy(self, eps, B):
        """(n,) psi [J/m^3]."""
        xp, B, m, _, _, _ = self._state(B, 0)
        C, _ = self._constants(xp)
        elastic = self._elastic_strain(xp, eps, m)
        squared = xp.einsum('ni,ni->n', B, B)
        return (0.5 * xp.einsum('nk,kl,nl->n', elastic, C, elastic) + squared / (2.0 * MU0)
                - self.saturation_magnetization * self._curve_energy(xp, squared))

    def stress(self, eps, B):
        """(n, 6) sigma = dpsi/deps = C (eps - eps_m(B)) [Pa]."""
        xp, _, m, _, _, _ = self._state(B, 0)
        C, _ = self._constants(xp)
        return self._elastic_strain(xp, eps, m) @ C

    def _strain_jacobian(self, xp, m, J):
        """(n, 6, 3) D = d eps_m / dB."""
        _, Q = self._constants(xp)
        return 2.0 * xp.einsum('kpq,nq,npj->nkj', Q, m, J)

    def field(self, eps, B):
        """(n, 3) H = dpsi/dB = B / mu0 - Ms m - D^T sigma [A/m]."""
        xp, B, m, J, _, _ = self._state(B, 1)
        C, _ = self._constants(xp)
        sigma = self._elastic_strain(xp, eps, m) @ C
        D = self._strain_jacobian(xp, m, J)
        return B / MU0 - self.saturation_magnetization * m - xp.einsum('nkj,nk->nj', D, sigma)

    def stress_and_field(self, eps, B):
        """(sigma (n, 6), H (n, 3)) in one pass."""
        xp, B, m, J, _, _ = self._state(B, 1)
        C, _ = self._constants(xp)
        sigma = self._elastic_strain(xp, eps, m) @ C
        D = self._strain_jacobian(xp, m, J)
        return sigma, B / MU0 - self.saturation_magnetization * m - xp.einsum('nkj,nk->nj', D, sigma)

    def _hessian_parts(self, eps, B, order=2):
        """Shared pieces of tangents / second_order: xp, B, m, J, K, g (curve terms up to `order`), sigma, D, E =
        d2 eps_m / dB2 (n, 6, 3, 3), S = sum_k sigma_k Q_k (n, 3, 3)."""
        xp, B, m, J, K, g = self._state(B, order)
        C, Q = self._constants(xp)
        sigma = self._elastic_strain(xp, eps, m) @ C
        D = self._strain_jacobian(xp, m, J)
        w = xp.einsum('kpq,nq->nkp', Q, m)                                     # Q_k m
        E = (2.0 * xp.einsum('npj,kpq,nql->nkjl', J, Q, J)
             + 2.0 * xp.einsum('nkp,npjl->nkjl', w, K))
        S = xp.einsum('nk,kpq->npq', sigma, Q)
        return xp, B, m, J, K, g, sigma, D, E, S

    def tangents(self, eps, B):
        """(C (n, 6, 6) = dsigma/deps, G (n, 6, 3) = dsigma/dB = (dH/deps)^T, N (n, 3, 3) = dH/dB)."""
        xp, B, m, J, K, g, sigma, D, E, S = self._hessian_parts(eps, B)
        C, _ = self._constants(xp)
        G = -xp.einsum('kl,nlj->nkj', C, D)
        identity = xp.eye(3)
        N = (identity / MU0 - self.saturation_magnetization * J - xp.einsum('nk,nkjl->njl', sigma, E)
             - xp.einsum('nkj,nkl->njl', D, G))
        n = B.shape[0]
        return xp.broadcast_to(C, (n, 6, 6)).copy(), G, N

    def second_order(self, eps, B, eps1, B1, eps2, B2):
        """(sigma2 (n, 6), H2 (n, 3)): psi''' at (eps, B) contracted with (eps1, B1) and (eps2, B2) (bilinear, no
        conjugation; complex perturbations allowed): sigma2 = psi_eps BB B1 B2, H2 = psi_B eps B (eps1 B2 + eps2 B1)
        + psi_BBB B1 B2."""
        xp, B, m, J, K, g, sigma, D, E, S = self._hessian_parts(eps, B, order=3)
        C, _ = self._constants(xp)
        T = -xp.einsum('qk,nkjl->nqjl', C, E)                                    # psi_eps BB
        Ms = self.saturation_magnetization
        v = xp.einsum('npq,nq->np', S, m)                                         # S m
        vB = xp.einsum('np,np->n', v, B)
        identity = xp.eye(3)
        delta = identity[None]
        # v_i L_ijlp of the third derivative of m (index order j, l, p)
        vL = 2.0 * g[1][:, None, None, None] * (v[:, :, None, None] * delta[:, None, :, :]
                                                 + v[:, None, :, None] * delta[:, :, None, :]
                                                 + v[:, None, None, :] * delta[:, :, :, None])
        BB = B[:, :, None] * B[:, None, :]
        vL = vL + 4.0 * g[2][:, None, None, None] * (
            B[:, None, None, :] * (v[:, :, None, None] * B[:, None, :, None] + v[:, None, :, None]
                                   * B[:, :, None, None] + vB[:, None, None, None] * delta[:, :, :, None])
            + v[:, None, None, :] * BB[:, :, :, None]
            + vB[:, None, None, None] * (delta[:, :, None, :] * B[:, None, :, None]
                                         + delta[:, None, :, :] * B[:, :, None, None]))
        vL = vL + 8.0 * g[3][:, None, None, None] * vB[:, None, None, None] * xp.einsum('nj,nl,np->njlp', B, B, B)
        stress_part = 2.0 * (xp.einsum('nijp,nik,nkl->njlp', K, S, J) + xp.einsum('nij,nik,nklp->njlp', J, S, K)
                             + xp.einsum('nkp,nki,nijl->njlp', J, S, K)) + 2.0 * vL
        CD = xp.einsum('kl,nlj->nkj', C, D)
        P = xp.einsum('nkc,nkab->nabc', CD, E)                                  # P[a, b, c] = sum_k CD_kc E_kab
        third = -Ms * K - stress_part + P + xp.transpose(P, (0, 1, 3, 2)) + xp.transpose(P, (0, 3, 1, 2))
        eps1, eps2 = xp.asarray(eps1), xp.asarray(eps2)
        B1, B2 = xp.asarray(B1), xp.asarray(B2)
        for name, value, columns in (('eps1', eps1, 6), ('eps2', eps2, 6), ('B1', B1, 3), ('B2', B2, 3)):
            _check_columns(value, columns, name)
        sigma2 = xp.einsum('nqjl,nj,nl->nq', T, B1, B2)
        H2 = (xp.einsum('nqpl,nq,nl->np', T, eps1, B2) + xp.einsum('nqpl,nq,nl->np', T, eps2, B1)
              + xp.einsum('npjl,nj,nl->np', third, B1, B2))
        return sigma2, H2

    def unstable_items(self, eps, B, dims=3):
        """Bool (n,) items whose leading dims x dims block of N = dH/dB is not positive definite (leading minors)."""
        N = self.tangents(eps, B)[2]
        return ~_positive_definite(N[:, :dims, :dims])


def isotropic_matrix(lame, shear) -> np.ndarray:
    """(6, 6) isotropic stiffness of the Lame pair."""
    stiffness = np.zeros((6, 6))
    stiffness[:3, :3] = lame
    stiffness[[0, 1, 2], [0, 1, 2]] += 2.0 * shear
    stiffness[[3, 4, 5], [3, 4, 5]] = shear
    return stiffness


def _model_quadratic_forms(lambda_100, lambda_111, rotation) -> np.ndarray:
    """(6, 3, 3) Q_k of the cubic law in model axes (engineering shear rows)."""
    crystal = np.zeros((3, 3, 3, 3))   # [a, b] tensor component -> its 3 x 3 quadratic form in crystal m
    identity = np.eye(3)
    for i in range(3):
        crystal[i, i] = 1.5 * lambda_100 * (np.outer(identity[i], identity[i]) - identity / 3.0)
    for i, j in ((1, 2), (0, 2), (0, 1)):
        pair = 0.75 * lambda_111 * (np.outer(identity[i], identity[j]) + np.outer(identity[j], identity[i]))
        crystal[i, j] = crystal[j, i] = pair    # tensor component 3/2 lambda_111 m_i m_j
    R = np.asarray(rotation, dtype=np.float64)
    # model tensor T_ij(m) = R_ia R_jb T_ab(R^T m): forms R_ia R_jb R P_ab R^T
    model = np.einsum('ia,jb,pr,abrs,qs->ijpq', R, R, R, crystal, R)
    forms = np.empty((6, 3, 3))
    for k, (i, j) in enumerate(VOIGT_PAIRS):
        forms[k] = model[i, j] * (1.0 if i == j else 2.0)
    forms = 0.5 * (forms + np.transpose(forms, (0, 2, 1)))
    forms.flags.writeable = False
    return forms


def _tanh_ratio_terms(xp, u, order):
    """[phi, phi', phi'', phi'''] of phi(u) = tanh(sqrt(u)) / sqrt(u) (derivatives in u; None above order): the
    Taylor series below SERIES_LIMIT, the closed forms above (x = sqrt(u), t = tanh x, q = sech^2 x, A = q x - t)."""
    small = u < SERIES_LIMIT
    us = xp.where(small, u, 0.0)
    series = []
    for k in range(order + 1):   # d^k/du^k sum c_n u^n = sum n! / (n - k)! c_n u^(n - k), by Horner
        total = xp.zeros(u.shape)
        for n in range(len(_TANH_SERIES) - 1, k - 1, -1):
            total = total * us + math.prod(range(n - k + 1, n + 1)) * _TANH_SERIES[n]
        series.append(total)
    x = xp.sqrt(xp.where(small, 1.0, u))
    decay = xp.exp(-2.0 * x)
    t = (1.0 - decay) / (1.0 + decay)
    q = 4.0 * decay / (1.0 + decay) ** 2
    A = q * x - t
    closed = [t / x]
    if order >= 1:
        closed.append(A / (2.0 * x ** 3))
    if order >= 2:
        closed.append(-t * q / (2.0 * x ** 3) - 3.0 * A / (4.0 * x ** 5))
    if order >= 3:
        closed.append(-(q * q - 2.0 * t * t * q) / (4.0 * x ** 4) + 3.0 * t * q / (2.0 * x ** 5)
                      + 15.0 * A / (8.0 * x ** 7))
    terms = [xp.where(small, s, c) for s, c in zip(series, closed)]
    return terms + [None] * (4 - len(terms))


def _check_columns(array, columns, name):
    if array.ndim != 2 or array.shape[1] != columns:
        raise ValueError(f'magneto-elastic law: {name} must be (n, {columns}), got {tuple(array.shape)}')


# ---- small dense helpers (vectorised, xp-agnostic) ----
def inverse_3x3(A):
    """(n, 3, 3) inverses by the adjugate (no batched LAPACK); ValueError on a singular block."""
    xp = array_module_of(A)
    a, b, c = A[:, 0, 0], A[:, 0, 1], A[:, 0, 2]
    d, e, f = A[:, 1, 0], A[:, 1, 1], A[:, 1, 2]
    g, h, i = A[:, 2, 0], A[:, 2, 1], A[:, 2, 2]
    cofactor = xp.stack([xp.stack([e * i - f * h, c * h - b * i, b * f - c * e], axis=-1),
                         xp.stack([f * g - d * i, a * i - c * g, c * d - a * f], axis=-1),
                         xp.stack([d * h - e * g, b * g - a * h, a * e - b * d], axis=-1)], axis=-2)
    det = a * cofactor[:, 0, 0] + b * cofactor[:, 1, 0] + c * cofactor[:, 2, 0]
    if bool(xp.any(det == 0.0)):
        raise ValueError('magneto-elastic law: singular 3 x 3 block')
    return cofactor / det[:, None, None]


def inverse_2x2(A):
    """(n, 2, 2) inverses; ValueError on a singular block."""
    xp = array_module_of(A)
    det = A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] * A[:, 1, 0]
    if bool(xp.any(det == 0.0)):
        raise ValueError('magneto-elastic law: singular 2 x 2 block')
    inverse = xp.empty_like(A)
    inverse[:, 0, 0] = A[:, 1, 1]
    inverse[:, 1, 1] = A[:, 0, 0]
    inverse[:, 0, 1] = -A[:, 0, 1]
    inverse[:, 1, 0] = -A[:, 1, 0]
    return inverse / det[:, None, None]


def _positive_definite(N):
    """Bool (n,) leading-minor test of symmetric (n, d, d) blocks, d in 1..3."""
    d = N.shape[-1]
    ok = N[:, 0, 0] > 0.0
    if d >= 2:
        ok &= N[:, 0, 0] * N[:, 1, 1] - N[:, 0, 1] * N[:, 1, 0] > 0.0
    if d >= 3:
        a, b, c = N[:, 0, 0], N[:, 0, 1], N[:, 0, 2]
        e, f, i = N[:, 1, 1], N[:, 1, 2], N[:, 2, 2]
        ok &= a * (e * i - f * f) - b * (b * i - f * c) + c * (b * f - e * c) > 0.0
    return ok


# ---- 2D reductions ----
def _stiffness_stack(stiffness, n, xp):
    stiffness = xp.asarray(stiffness, dtype=np.float64)
    if stiffness.ndim == 2:
        stiffness = xp.broadcast_to(stiffness, (n, 6, 6))
    return stiffness


def reduce_2d(kind, stiffness, coupling=None, reluctivity=None, stress=None, field=None):
    """2D tensors of a full state (any argument None passes None): (C_r (n, 4, 4), G_r (n, 4, 2), N_r (n, 2, 2),
    sigma_r (n, 4), H_r (n, 2)), rows (xx, yy, zz, xy), B / H columns (x, y). stiffness (6, 6) or (n, 6, 6) = dsigma /
    deps, coupling G (n, 6, 3), reluctivity N (n, 3, 3), stress / field: a stress (n, 6) and field (n, 3) at fixed
    strain and B (the law's state, an initial stress, a second-order source).
    - plane_strain / axisymmetric: eps_yz = eps_xz = 0, B_z = 0 (rows and columns picked; axisymmetric zz = hoop).
    - plane_stress: sigma_o = 0 (o = zz, yz, xz) condensed: C_r = C_pp - C_po C_oo^-1 C_op, G_r = G_p - C_po C_oo^-1
      G_o, N_r = N - G_o^T C_oo^-1 G_o, sigma_r = sigma_p - C_po C_oo^-1 sigma_o, H_r = H - G_o^T C_oo^-1 sigma_o;
      the zz row / column of C_r, the zz row of G_r and sigma_r are 0 (eps_zz follows: expand_2d)."""
    if kind not in REDUCTIONS:
        raise ValueError(f'reduce_2d: kind must be one of {REDUCTIONS}, got {kind!r}')
    present = [value for value in (stress, field, coupling, reluctivity) if value is not None]
    xp = array_module_of(present[0]) if present else array_module_of(stiffness)
    n = (present[0].shape[0] if present else (stiffness.shape[0] if np.ndim(stiffness) == 3 else 1))
    C = _stiffness_stack(stiffness, n, xp)
    rows = list(IN_PLANE_2D)
    if kind != PLANE_STRESS:
        C_r = C[:, rows][:, :, rows]
        G_r = None if coupling is None else coupling[:, rows, :2]
        N_r = None if reluctivity is None else reluctivity[:, :2, :2]
        sigma_r = None if stress is None else stress[:, rows]
        H_r = None if field is None else field[:, :2]
        return C_r, G_r, N_r, sigma_r, H_r
    condensed = list(CONDENSED_2D)
    inverse = inverse_3x3(C[:, condensed][:, :, condensed])
    C_po = C[:, rows][:, :, condensed]                                  # (n, 4, 3); its zz row is replaced below
    C_r = C[:, rows][:, :, rows] - xp.einsum('nac,ncd,nbd->nab', C_po, inverse, C_po)
    C_r[:, 2, :] = 0.0
    C_r[:, :, 2] = 0.0
    G_r = N_r = sigma_r = H_r = None
    if coupling is not None:
        G_o = coupling[:, condensed, :2]
        G_r = coupling[:, rows, :2] - xp.einsum('nac,ncd,ndj->naj', C_po, inverse, G_o)
        G_r[:, 2, :] = 0.0
    if reluctivity is not None:
        if coupling is None:
            raise ValueError('reduce_2d: a plane-stress reluctivity needs the coupling G')
        G_o = coupling[:, condensed, :2]
        N_r = reluctivity[:, :2, :2] - xp.einsum('nci,ncd,ndj->nij', G_o, inverse, G_o)
    if stress is not None:
        sigma_o = stress[:, condensed]
        sigma_r = stress[:, rows] - xp.einsum('nac,ncd,nd->na', C_po, inverse, sigma_o)
        sigma_r[:, 2] = 0.0
        if field is not None:
            if coupling is None:
                raise ValueError('reduce_2d: a plane-stress field needs the coupling G')
            H_r = field[:, :2] - xp.einsum('nci,ncd,nd->ni', coupling[:, condensed, :2], inverse, sigma_o)
    elif field is not None:
        raise ValueError('reduce_2d: a plane-stress field needs the stress of the same state')
    return C_r, G_r, N_r, sigma_r, H_r


def pad_2d(eps_r, B_r):
    """Full (n, 6) eps and (n, 3) B of 2D arrays (eps_r (n, 4) xx, yy, zz, xy; B_r (n, 2)): yz = xz = 0, B_z = 0."""
    xp = array_module_of(eps_r)
    eps = xp.zeros((eps_r.shape[0], 6), dtype=xp.result_type(eps_r, np.float64))
    eps[:, list(IN_PLANE_2D)] = eps_r
    B = xp.zeros((B_r.shape[0], 3), dtype=xp.result_type(B_r, np.float64))
    B[:, :2] = B_r
    return eps, B


def expand_2d(kind, eps_r, B_r, stiffness=None, stress=None):
    """Full (eps (n, 6), B (n, 3)) of a 2D state (pad_2d); plane_stress fills eps_zz, eps_yz, eps_xz from sigma_o = 0:
    eps_o = -C_oo^-1 sigma_o(padded state), with `stress` (n, 6) the stress of the padded state (eps_zz input ignored,
    taken 0): the law's stress(pad) for a static state, C eps1 + G B1 of the padded perturbation for a first-order
    one (affine in eps, so exact)."""
    eps, B = pad_2d(eps_r, B_r)
    if kind != PLANE_STRESS:
        if kind not in REDUCTIONS:
            raise ValueError(f'expand_2d: kind must be one of {REDUCTIONS}, got {kind!r}')
        return eps, B
    if stiffness is None or stress is None:
        raise ValueError('expand_2d: plane stress needs the stiffness and the stress of the padded state')
    xp = array_module_of(eps)
    if bool(xp.any(eps[:, 2] != 0.0)):
        raise ValueError('expand_2d: plane stress takes eps_zz from sigma_zz = 0: pass eps_zz = 0 and the stress of '
                         'that state')
    condensed = list(CONDENSED_2D)
    C = _stiffness_stack(stiffness, eps.shape[0], xp)
    inverse = inverse_3x3(C[:, condensed][:, :, condensed])
    eps[:, condensed] = -xp.einsum('ncd,nd->nc', inverse, stress[:, condensed])
    return eps, B
