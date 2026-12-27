"""Layer modes and scattering matrices of the RCWA, batched over a leading axis of incidence angles (solver convention
exp(-i omega t), lengths in units of 1 / k0, H~ = Z0 H).

Fields of one layer: the 2 nh tangential Fourier amplitudes [E_x; E_y] = W (exp(i q z) c+ + exp(i q (d - z)) c-),
[H~_x; H~_y] = V (exp(i q z) c+ - exp(i q (d - z)) c-), forward amplitudes referred to the layer top and backward
ones to its bottom, so no propagation factor exceeds 1 (the stable S-matrix recursion). With P, Q of
d/dz [E] = i P [H~], d/dz [H~] = i Q [E]: q^2 = eig(P Q) with Im q > 0 (or q > 0 when real), V = Q W / q. Uniform media
need no eigensolve: W = I, q = k_z (both polarisations), V of 2 x 2 diagonal blocks with an analytic inverse.

P and Q: curl E = i H~ and curl H~ = -i D (lengths in 1 / k0), d/dx -> i K_x, d/dy -> i K_y, D_z = [[eps]] E_z and the
in-plane D_x = eps_xx E_x + eps_xy E_y, D_y = eps_yx E_x + eps_yy E_y of the Convolution (eps_xy = eps_yx = 0 except
with the normal-vector rule). The z rows give H~_z = K_x E_y - K_y E_x and E_z = -[[eps]]^-1 (K_x H~_y - K_y H~_x).
The x and y rows of curl H~ are then
    d/dz H~_y = i (K_y H~_z + D_x) = i [(eps_xx - K_y^2) E_x + (K_y K_x + eps_xy) E_y]
    d/dz H~_x = i (K_x H~_z - D_y) = i [(-K_x K_y - eps_yx) E_x + (K_x^2 - eps_yy) E_y],
so Q = [[-K_x K_y - eps_yx, K_x^2 - eps_yy], [eps_xx - K_y^2, K_x K_y + eps_xy]] (rows H~_x, H~_y). Those of curl E hold
eps only through E_z: P = [[K_x [[eps]]^-1 K_y, I - K_x [[eps]]^-1 K_x], [K_y [[eps]]^-1 K_y - I, -K_y [[eps]]^-1 K_x]].

An S matrix is (S11, S12, S21, S22): outgoing (backward on the left, forward on the right) = S (forward in on the
left, backward in on the right); `star` is the Redheffer product."""
from dataclasses import dataclass

import numpy as np

WOOD_TOLERANCE = 1e-10   # |k_z| / k0 or |q| below this: an order grazes (Rayleigh / Wood anomaly) -> ValueError
_BRANCH_TOLERANCE = 1e-10   # relative Im q below which q counts as real (round-off) when choosing the forward root


@dataclass(frozen=True, eq=False)
class Modes:
    """Modes of one region for a batch of incidences: w / w_inverse (b, 2 nh, 2 nh) or None (identity: uniform), v /
    v_inverse (b, 2 nh, 2 nh), q (b, 2 nh) normalised propagation constants; eps (uniform permittivity, complex) or
    None, eps_zz_inverse (nh, nh) of a patterned layer or None."""
    w: object
    w_inverse: object
    v: np.ndarray
    v_inverse: np.ndarray
    q: np.ndarray
    eps: object = None
    eps_zz_inverse: object = None


def forward_root(squared):
    """sqrt with the forward branch: Im q > 0, or q > 0 where Im q is round-off."""
    root = np.sqrt(np.asarray(squared, dtype=np.complex128))
    flip = (root.imag < 0.0) & (-root.imag > _BRANCH_TOLERANCE * np.abs(root))
    return np.where(flip, -root, root)


def _check_grazing(values, where):
    smallest = float(np.min(np.abs(values))) if values.size else np.inf
    if smallest < WOOD_TOLERANCE:
        raise ValueError(f'{where}: a diffraction order grazes the layers (|k_z| / k0 = {smallest:.3g}, a Rayleigh / '
                         'Wood anomaly); shift the wavelength or angle slightly')


def uniform_blocks(kx, ky, eps, kz):
    """Diagonal blocks (v00, v01, v10, v11) of V and of V^-1 of a uniform medium (each (b, nh))."""
    kxy = kx * ky
    v = (-kxy / kz, (kx * kx - eps) / kz, (eps - ky * ky) / kz, kxy / kz)
    scale = 1.0 / (eps * kz)
    v_inverse = (kxy * scale, (eps - kx * kx) * scale, (ky * ky - eps) * scale, -kxy * scale)
    return v, v_inverse


def block_matrix(b00, b01, b10, b11):
    """Dense (b, 2 nh, 2 nh) of four diagonal blocks given as (b, nh) arrays."""
    batch, count = b00.shape
    dense = np.zeros((batch, 2 * count, 2 * count), dtype=np.complex128)
    index = np.arange(count)
    dense[:, index, index] = b00
    dense[:, index, index + count] = b01
    dense[:, index + count, index] = b10
    dense[:, index + count, index + count] = b11
    return dense


def uniform_modes(kx, ky, eps, where, outgoing=False) -> Modes:
    """Modes of a uniform isotropic medium (solver-convention permittivity) for normalised kx, ky (b, nh). A layer's
    result does not depend on the sign of k_z; outgoing (a substrate that may have gain): Re k_z > 0 where the lossless
    order propagates, so a wave in a gain medium leaves the stack and grows."""
    squared = eps - kx * kx - ky * ky
    kz = forward_root(squared)
    if outgoing:
        kz = np.where((np.real(squared) > 0.0) & (kz.real < 0.0), -kz, kz)
    _check_grazing(kz, where)
    v, v_inverse = uniform_blocks(kx, ky, eps, kz)
    return Modes(w=None, w_inverse=None, v=block_matrix(*v), v_inverse=block_matrix(*v_inverse),
                 q=np.concatenate((kz, kz), axis=1), eps=complex(eps))


def patterned_modes(conv, kx, ky, planar, where) -> Modes:
    """Modes of a patterned layer from its Convolution (solver convention) for normalised kx, ky (b, nh); planar =
    a 1D grating at ky = 0, where E_x (TM) and E_y (TE) decouple into two nh x nh eigenproblems (no eps_xy in 1D)."""
    batch, count = kx.shape
    eye = np.eye(count)
    kx_rows, kx_cols = kx[:, :, None], kx[:, None, :]
    ky_rows, ky_cols = ky[:, :, None], ky[:, None, :]
    inverse = conv.eps_zz_inverse[None]
    q_matrix = np.empty((batch, 2 * count, 2 * count), dtype=np.complex128)
    q_matrix[:, :count, :count] = -(kx * ky)[:, :, None] * eye
    q_matrix[:, :count, count:] = (kx * kx)[:, :, None] * eye - conv.eps_yy
    q_matrix[:, count:, :count] = conv.eps_xx - (ky * ky)[:, :, None] * eye
    q_matrix[:, count:, count:] = (kx * ky)[:, :, None] * eye
    if conv.eps_xy is not None:
        q_matrix[:, :count, :count] -= conv.eps_yx
        q_matrix[:, count:, count:] += conv.eps_xy
    if planar:
        # P Q = diag((I - Kx eps_zz^-1 Kx) eps_xx, eps_yy - Kx^2) on (E_x, E_y)
        tm = (eye - kx_rows * inverse * kx_cols) @ conv.eps_xx
        te = conv.eps_yy[None] - (kx * kx)[:, :, None] * eye
        squared_tm, w_tm = np.linalg.eig(tm)
        squared_te, w_te = np.linalg.eig(te)
        w = np.zeros((batch, 2 * count, 2 * count), dtype=np.complex128)
        w[:, :count, :count] = w_tm
        w[:, count:, count:] = w_te
        squared = np.concatenate((squared_tm, squared_te), axis=1)
    else:
        p_matrix = np.empty((batch, 2 * count, 2 * count), dtype=np.complex128)
        p_matrix[:, :count, :count] = kx_rows * inverse * ky_cols
        p_matrix[:, :count, count:] = eye - kx_rows * inverse * kx_cols
        p_matrix[:, count:, :count] = ky_rows * inverse * ky_cols - eye
        p_matrix[:, count:, count:] = -ky_rows * inverse * kx_cols
        squared, w = np.linalg.eig(p_matrix @ q_matrix)
    q = forward_root(squared)
    _check_grazing(q, where)
    v = (q_matrix @ w) / q[:, None, :]
    return Modes(w=w, w_inverse=np.linalg.inv(w), v=v, v_inverse=np.linalg.inv(v), q=q,
                 eps_zz_inverse=conv.eps_zz_inverse)


def _product(left, right):
    """left @ right with None = identity (None when both are)."""
    if left is None:
        return right
    if right is None:
        return left
    return left @ right


def interface(upper: Modes, lower: Modes):
    """S matrix of the interface from `upper` to `lower` (amplitudes at the interface on both sides)."""
    m = _product(upper.w_inverse, lower.w)
    n = upper.v_inverse @ lower.v
    eye = np.eye(n.shape[-1])
    total = n + eye if m is None else m + n
    total_inverse = np.linalg.inv(total)
    n_total = n @ total_inverse
    s11 = eye - 2.0 * n_total
    s12 = 2.0 * n_total if m is None else 2.0 * (n_total @ m)
    s21 = 2.0 * total_inverse
    s22 = 2.0 * (total_inverse @ n) - eye
    return s11, s12, s21, s22


def star(first, second):
    """Redheffer star product: `first` (ports 1 -> 2) followed by `second` (ports 2 -> 3)."""
    a11, a12, a21, a22 = first
    b11, b12, b21, b22 = second
    eye = np.eye(a22.shape[-1])
    count = a21.shape[-1]
    # F = (I - B11 A22)^-1 on [B11 A21, B12]; G = (I - A22 B11)^-1 = I + A22 F B11
    solved = np.linalg.solve(eye - b11 @ a22, np.concatenate((b11 @ a21, b12), axis=-1))
    f_b11_a21, f_b12 = solved[..., :count], solved[..., count:]
    return (a11 + a12 @ f_b11_a21, a12 @ f_b12, b21 @ (a21 + a22 @ f_b11_a21), b22 + b21 @ (a22 @ f_b12))


def propagate_then(phase, s):
    """Propagation through a layer (phase = exp(i q k0 d), (b, n)) followed by the S matrix s."""
    s11, s12, s21, s22 = s
    return phase[:, :, None] * s11 * phase[:, None, :], phase[:, :, None] * s12, s21 * phase[:, None, :], s22


def then_propagate(s, phase):
    """The S matrix s followed by propagation through a layer (phase (b, n))."""
    s11, s12, s21, s22 = s
    return s11, s12 * phase[:, None, :], phase[:, :, None] * s21, phase[:, :, None] * s22 * phase[:, None, :]
