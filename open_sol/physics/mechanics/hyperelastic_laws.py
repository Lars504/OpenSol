"""Compressible neo-Hookean and decoupled Mooney-Rivlin solids (constitutive.LAWS): first Piola-Kirchhoff stress P and
the closed form of its tangent A_ab = dP_a / dF_b at the points of the nonlinear solids, for the reduced F of plane
strain and axial symmetry (5 columns) and the full F (9 columns). Host numpy float64, in blocks of points."""
# With H = F^-T: dJ / dF = J H, d H_iJ / d F_kL = -X, X = H_iL H_kJ; C = F^T F, B = F F^T, I1 = tr C,
# I2 = (I1^2 - tr C^2) / 2, G = dI2 / dF = 2 (I1 F - F C); a = (i, J), b = (k, L), 1 = delta_ik delta_JL.
# Neo-Hookean, W = mu / 2 (I1 - 3) - mu ln J + lambda / 2 ln^2 J, lambda = K - 2 mu / 3:
#   P = mu F + (lambda ln J - mu) H,   A = mu 1 + lambda H H + (mu - lambda ln J) X
# Mooney-Rivlin, W = C10 (J^-2/3 I1 - 3) + C01 (J^-4/3 I2 - 3) + kappa / 2 (J - 1)^2, c = C10 J^-2/3, d = C01 J^-4/3:
#   P = 2 c F + d G + s H,   s = -2/3 c I1 - 4/3 d I2 + kappa (J - 1) J
#   A = 2 c 1 + d (4 F F + 2 I1 1 - 2 (delta_ik C_LJ + F_iL F_kJ + B_ik delta_LJ)) + H V + V H - s X,
#       V = -4/3 (c F + d G) + (4/9 c I1 + 16/9 d I2 + kappa (2 J - 1) J) H / 2
# The reduced F is the full one without its four columns that are zero there (F_xz, F_yz, F_zx, F_zy): the same terms,
# a factor that lies in such a column is zero.
from types import SimpleNamespace

import numpy as np

BLOCK_POINTS = 2048   # points worked on at once: their tangents stay in the cache


def _columns(size, pairs) -> SimpleNamespace:
    """What the terms of a layout pick from the columns `pairs` (i, J) of F ('size': a zero column added to them)."""
    at = {pair: index for index, pair in enumerate(pairs)}
    left = np.array([[at.get((i, l), size) for _, l in pairs] for i, _ in pairs])    # the column (i, L) of a, b
    right = np.array([[at.get((k, j), size) for k, _ in pairs] for _, j in pairs])   # (k, J)
    rows = [[a, b, 3 * j + l] for a, (i, j) in enumerate(pairs) for b, (k, l) in enumerate(pairs) if i == k]
    columns = [[a, b, 3 * i + k] for a, (i, j) in enumerate(pairs) for b, (k, l) in enumerate(pairs) if j == l]
    return SimpleNamespace(pairs=pairs, at=at, left=left, right=right, diagonal=np.arange(size),
                           rows=np.array(rows).T, columns=np.array(columns).T)


_COLUMNS = {5: _columns(5, ((0, 0), (0, 1), (1, 0), (1, 1), (2, 2))),
            9: _columns(9, tuple((i, j) for i in range(3) for j in range(3)))}


def _inverse_transpose(f, what) -> tuple:
    """(H = F^-T with a zero column added, J) of the columns f (5 or 9, n)."""
    inverse = np.zeros((len(f) + 1, f.shape[1]))
    if len(f) == 5:
        xx, xy, yx, yy, zz = f
        planar = xx * yy - xy * yx
        volume = planar * zz
        cofactors = yy * zz, -yx * zz, -xy * zz, xx * zz, planar
    else:
        f00, f01, f02, f10, f11, f12, f20, f21, f22 = f
        cofactors = (f11 * f22 - f12 * f21, f12 * f20 - f10 * f22, f10 * f21 - f11 * f20,
                     f02 * f21 - f01 * f22, f00 * f22 - f02 * f20, f01 * f20 - f00 * f21,
                     f01 * f12 - f02 * f11, f02 * f10 - f00 * f12, f00 * f11 - f01 * f10)
        volume = f00 * cofactors[0] + f01 * cofactors[1] + f02 * cofactors[2]
    if not np.all(volume > 0.0):
        raise FloatingPointError(f'{what}: J <= 0 (an element inverted)')
    for target, cofactor in zip(inverse, cofactors):
        np.divide(cofactor, volume, out=target)
    return inverse, volume


def _blockwise(block, deformation, constants) -> tuple:
    """(P (N, k), A (N, k, k)) of block(f columns (k, n), constants there, layout) -> (P (k, n), A (k, k, n))."""
    count, size = deformation.shape
    layout = _COLUMNS[size]
    first, tangent = np.empty((count, size)), np.empty((count, size, size))
    constants = [np.asarray(value, dtype=np.float64) for value in constants]
    for start in range(0, count, BLOCK_POINTS):
        rows = slice(start, start + BLOCK_POINTS)
        stress, moduli = block(np.ascontiguousarray(deformation[rows].T),
                               [value[rows] if value.ndim else value for value in constants], layout)
        first[rows] = stress.T
        tangent[rows] = moduli.transpose(2, 0, 1)
    return first, tangent


def _neo_hookean(f, constants, layout) -> tuple:
    shear, lam = constants
    padded, volume = _inverse_transpose(f, 'neo_hookean')
    inverse = padded[:-1]
    turning = shear - lam * np.log(volume)
    moduli = padded[layout.left]
    moduli *= padded[layout.right]
    moduli *= turning
    moduli += (lam * inverse)[:, None] * inverse[None]
    moduli[layout.diagonal, layout.diagonal] += shear
    return shear * f - turning * inverse, moduli


def _mooney_rivlin(f, constants, layout) -> tuple:
    c10, c01, kappa = constants
    padded, volume = _inverse_transpose(f, 'mooney_rivlin')
    inverse = padded[:-1]
    full = np.zeros((3, 3, f.shape[1]))
    for column, (i, j) in zip(f, layout.pairs):
        full[i, j] = column
    right = np.einsum('kin,kjn->ijn', full, full)   # C
    left = np.einsum('ikn,jkn->ijn', full, full)    # B
    first_invariant = right[0, 0] + right[1, 1] + right[2, 2]
    second_invariant = 0.5 * (first_invariant * first_invariant - np.einsum('ijn,ijn->n', right, right))
    stretched = np.einsum('ikn,kjn->ijn', full, right)   # F C
    slope = np.stack([2.0 * (first_invariant * column - stretched[i, j])
                      for column, (i, j) in zip(f, layout.pairs)])   # G
    cube = np.cbrt(volume)
    c = c10 / (cube * cube)
    d = c01 / (cube * volume)
    s = kappa * (volume - 1.0) * volume - 2.0 / 3.0 * c * first_invariant - 4.0 / 3.0 * d * second_invariant
    volumetric = (4.0 * c * first_invariant + 16.0 * d * second_invariant) / 9.0 + kappa * (2.0 * volume - 1.0) * volume
    mixed = -4.0 / 3.0 * (c * f + d * slope) + 0.5 * volumetric * inverse   # V
    moduli = padded[layout.left]
    moduli *= padded[layout.right]
    moduli *= -s
    outer = inverse[:, None] * mixed[None]
    moduli += outer
    moduli += outer.transpose(1, 0, 2)
    moduli += (4.0 * d * f)[:, None] * f[None]
    stress = 2.0 * c * f + d * slope + s * inverse
    padded[:-1] = f   # `inverse` is gone
    crossed = padded[layout.left]
    crossed *= padded[layout.right]
    crossed *= 2.0 * d
    moduli -= crossed
    a, b, entry = layout.rows
    moduli[a, b] -= 2.0 * d * right.reshape(9, -1)[entry]
    a, b, entry = layout.columns
    moduli[a, b] -= 2.0 * d * left.reshape(9, -1)[entry]
    moduli[layout.diagonal, layout.diagonal] += 2.0 * (c + d * first_invariant)
    return stress, moduli


def neo_hookean(deformation, bulk, shear) -> tuple:
    """(P, A) of the compressible neo-Hookean solid at F rows (N, 5) or (N, 9); bulk, shear [Pa]: numbers or (N,).
    FloatingPointError where J <= 0."""
    return _blockwise(_neo_hookean, deformation, (shear, bulk - 2.0 * shear / 3.0))


def mooney_rivlin(deformation, c10, c01, bulk) -> tuple:
    """(P, A) of the decoupled Mooney-Rivlin solid at F rows (N, 5) or (N, 9); constants [Pa]: numbers or (N,).
    FloatingPointError where J <= 0."""
    return _blockwise(_mooney_rivlin, deformation, (c10, c01, bulk))
