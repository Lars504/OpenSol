"""Second-order susceptibility tensors of crystals (numpy only): the d_il of a crystal class, Voigt d -> rank-3
chi(2), crystal cuts, rotation of a tensor; shared by the nonlinear frequency-domain physics and the mode overlaps."""
import numpy as np

# Voigt index l of the source pair (j, k): 1 xx, 2 yy, 3 zz, 4 yz, 5 xz, 6 xy (0-based below)
VOIGT_PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))

# Independent d_il [m/V] per crystal class (full crystal symmetry; Kleinman holds when the listed values satisfy it,
# e.g. 6mm d15 = d31, mm2 d15 = d31 and d24 = d32, 32 d14 = 0). 3m ties d15 = d31 (Kleinman) and keeps the mirror
# perpendicular to crystal x (Boyd's table). -42m has its two-fold axes along crystal x and y and the mirrors between
# them (d25 = d14; Kleinman: d36 = d14). -6m2 has the mirror perpendicular to crystal x like 3m, so the in-plane
# two-fold axis lies along crystal y (d16 = d21 = -d22); the other setting (two-fold axis along x) has d11 instead: turn
# the crystal by 30 degrees about c. 'general' = all 18 d_il.
CRYSTAL_CLASSES = {
    '3m': ('d22', 'd31', 'd33'),
    '-43m': ('d14',),
    '-42m': ('d14', 'd36'),
    '-6m2': ('d22',),
    '6mm': ('d15', 'd31', 'd33'),
    'mm2': ('d15', 'd24', 'd31', 'd32', 'd33'),
    '32': ('d11', 'd14'),
    'general': tuple(f'd{i}{l}' for i in range(1, 4) for l in range(1, 7)),
}

# Crystal c axis (crystal z) along model z / x / y; cyclic axis permutations (proper rotations).
CUT_ROTATIONS = {
    'z_cut': np.eye(3),
    'x_cut': np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),   # crystal x, y, z -> model y, z, x
    'y_cut': np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),   # crystal x, y, z -> model z, x, y
}


def voigt_matrix(crystal_class, coefficients):
    """(3, 6) float64 d_il [m/V] of a crystal class from {name: value} (missing names = 0); ValueError for an unknown
    class or a coefficient the class does not have."""
    if crystal_class not in CRYSTAL_CLASSES:
        raise ValueError(f"crystal_class must be one of {', '.join(CRYSTAL_CLASSES)}, got {crystal_class!r}")
    allowed = CRYSTAL_CLASSES[crystal_class]
    unknown = sorted(set(coefficients) - set(allowed))
    if unknown:
        raise ValueError(f"crystal class {crystal_class} has the coefficients {', '.join(allowed)}; got {unknown}")
    value = {name: float(coefficients.get(name, 0.0)) for name in allowed}
    d = np.zeros((3, 6))
    if crystal_class == 'general':
        for name, entry in value.items():
            d[int(name[1]) - 1, int(name[2]) - 1] = entry
    elif crystal_class == '3m':
        d[0, 4] = d[1, 3] = value['d31']   # d15 = d24 = d31
        d[0, 5] = d[1, 0] = -value['d22']
        d[1, 1] = value['d22']
        d[2, 0] = d[2, 1] = value['d31']
        d[2, 2] = value['d33']
    elif crystal_class == '-43m':
        d[0, 3] = d[1, 4] = d[2, 5] = value['d14']
    elif crystal_class == '-42m':
        d[0, 3] = d[1, 4] = value['d14']
        d[2, 5] = value['d36']
    elif crystal_class == '-6m2':
        d[0, 5] = d[1, 0] = -value['d22']
        d[1, 1] = value['d22']
    elif crystal_class == '6mm':
        d[0, 4] = d[1, 3] = value['d15']
        d[2, 0] = d[2, 1] = value['d31']
        d[2, 2] = value['d33']
    elif crystal_class == 'mm2':
        d[0, 4] = value['d15']
        d[1, 3] = value['d24']
        d[2, 0], d[2, 1], d[2, 2] = value['d31'], value['d32'], value['d33']
    else:   # '32'
        d[0, 0] = value['d11']
        d[0, 1] = d[1, 5] = -value['d11']
        d[0, 3] = value['d14']
        d[1, 4] = -value['d14']
    return d


def chi2_from_voigt(d):
    """(3, 3, 3) chi(2)_ijk = 2 d_il, l = Voigt index of (j, k) (symmetric in j, k) [m/V]."""
    d = np.asarray(d, dtype=np.float64)
    if d.shape != (3, 6):
        raise ValueError(f"Voigt d must have shape (3, 6), got {d.shape}")
    chi2 = np.zeros((3, 3, 3))
    for l, (j, k) in enumerate(VOIGT_PAIRS):
        chi2[:, j, k] = chi2[:, k, j] = 2.0 * d[:, l]
    return chi2


def rotate_tensor(tensor, rotation):
    """Tensor of any rank in the rotated axes: T'_{ij..} = R_ia R_jb .. T_ab.. (rotation (3, 3) orthogonal)."""
    rotated = np.asarray(tensor)
    rotation = np.asarray(rotation, dtype=np.float64)
    for axis in range(rotated.ndim):
        rotated = np.moveaxis(np.tensordot(rotation, rotated, axes=([1], [axis])), 0, axis)
    return rotated
