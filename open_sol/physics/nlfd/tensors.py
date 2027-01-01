"""Nonlinear susceptibility tensors (numpy only, GUI-thread safe): crystal-class Voigt d -> rank-3 chi(2), rotations to
the model axes, isotropic / cubic / general chi(3) and the n2 / beta_TPA <-> chi(3) conversion."""
# Conventions: exp(+j omega t); P_k = eps0 2^(1-n) sum chi(n) : E..E over ordered signed
# source tuples, so d [m/V] = chi(2) / 2 and Im chi(3) < 0 is loss. A rotation R maps crystal axes to model axes
# (column a = crystal axis a in model coordinates): T'_{ij..} = R_ia R_jb .. T_ab..
import itertools
import math

import numpy as np

from ...core.constants import C0, EPS0
from ...core.nonlinear_crystals import (CRYSTAL_CLASSES, CUT_ROTATIONS, VOIGT_PAIRS, chi2_from_voigt,   # noqa: F401
                                     rotate_tensor, voigt_matrix)

def euler_rotation(alpha, beta, gamma):
    """(3, 3) rotation crystal -> model axes of z-x-z Euler angles [deg]: Rz(alpha) Rx(beta) Rz(gamma)."""
    def about_z(angle):
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    c, s = math.cos(math.radians(beta)), math.sin(math.radians(beta))
    about_x = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    return about_z(alpha) @ about_x @ about_z(gamma)


def symmetrize_sources(tensor):
    """Mean over the permutations of the source indices (all but the first): intrinsic permutation symmetry."""
    tensor = np.asarray(tensor)
    order = tensor.ndim - 1
    permutations = list(itertools.permutations(range(1, order + 1)))
    return sum(np.transpose(tensor, (0, *permutation)) for permutation in permutations) / len(permutations)


def kleinman_asymmetry(tensor):
    """max |T - T permuted| / max |T| over every index permutation (0 = full permutation symmetry; 0 for T = 0)."""
    tensor = np.asarray(tensor)
    scale = float(np.max(np.abs(tensor)))
    if scale == 0.0:
        return 0.0
    deviation = max(float(np.max(np.abs(tensor - np.transpose(tensor, permutation))))
                    for permutation in itertools.permutations(range(tensor.ndim)))
    return deviation / scale


def chi3_isotropic(chi_xxxx):
    """(3, 3, 3, 3) isotropic chi(3) [m^2/V^2]: chi_xxyy = chi_xyxy = chi_xyyx = chi_xxxx / 3 (real or complex)."""
    return chi3_cubic(chi_xxxx, 1.0)


def chi3_cubic(chi_xxxx, anisotropy):
    """(3, 3, 3, 3) cubic chi(3) in crystal axes: chi_iiii = chi_xxxx, chi_iijj = chi_ijij = chi_ijji = anisotropy
    chi_xxxx / 3 (anisotropy rho = 3 chi_xxyy / chi_xxxx; 1 = isotropic, Si ~1.27 at 1.55 um)."""
    chi_xxxx = complex(chi_xxxx)
    pair_value = complex(anisotropy) * chi_xxxx / 3.0
    delta = np.eye(3)
    tensor = pair_value * (np.einsum('ij,kl->ijkl', delta, delta) + np.einsum('ik,jl->ijkl', delta, delta)
                           + np.einsum('il,jk->ijkl', delta, delta))
    for i in range(3):
        tensor[i, i, i, i] = chi_xxxx
    return tensor if tensor.imag.any() else tensor.real


def chi3_general(rows, chi_xxxx):
    """(3, 3, 3, 3) chi(3) in crystal axes from rows (ijkl, kerr_ratio, tpa_ratio): chi_ijkl = kerr_ratio Re(chi_xxxx) +
    j tpa_ratio Im(chi_xxxx), ijkl the four-digit number of the axes (1 x, 2 y, 3 z; i the polarisation, e.g. 1122).
    A row also sets the permutations of j, k, l (intrinsic permutation symmetry); components without a row are 0.
    ValueError: no such component, two rows that give permutations of one component different values, a negative
    tpa_ratio of iiii (gain)."""
    chi_xxxx = complex(chi_xxxx)
    tensor, given = np.zeros((3, 3, 3, 3), dtype=np.complex128), {}
    for code, kerr_ratio, tpa_ratio in rows:
        text = str(int(code)) if float(code).is_integer() else repr(code)
        if len(text) != 4 or not set(text) <= set('123'):
            raise ValueError(f'chi3 component {text}: ijkl is a four-digit number of the digits 1 (x), 2 (y) and 3 '
                             '(z), e.g. 1122')
        first, *sources = (int(digit) - 1 for digit in text)
        key, ratios = (first, *sorted(sources)), (float(kerr_ratio), float(tpa_ratio))
        if first == min(sources) == max(sources) and ratios[1] < 0.0:
            raise ValueError(f'chi3 component {text}: tpa_ratio must be >= 0 (a negative one amplifies the light)')
        earlier = given.setdefault(key, (text, ratios))
        if earlier[1] != ratios:
            raise ValueError(f'chi3 components {earlier[0]} and {text} differ only in the order of the last three '
                             'indices, so they are one component (intrinsic permutation symmetry), but the table gives '
                             f'them the ratios {earlier[1]} and {ratios}')
        for permutation in itertools.permutations(sources):
            tensor[(first, *permutation)] = complex(ratios[0] * chi_xxxx.real, ratios[1] * chi_xxxx.imag)
    return tensor if tensor.imag.any() else tensor.real


def chi3_from_n2_beta(n2, beta_tpa, background_index, reference_omega):
    """Complex chi_xxxx [m^2/V^2] = (4 eps0 c n0^2 / 3) (n2 - j c beta / (2 omega_ref)); n2 [m^2/W], beta [m/W],
    omega_ref [rad/s] (exp(+j omega t): TPA gives Im chi3 < 0)."""
    reference_omega = float(reference_omega)
    if not (math.isfinite(reference_omega) and reference_omega > 0.0):
        raise ValueError(f"reference angular frequency must be finite and > 0 [rad/s], got {reference_omega!r}")
    scale = 4.0 * EPS0 * C0 * float(background_index) ** 2 / 3.0
    return scale * complex(float(n2), -C0 * float(beta_tpa) / (2.0 * reference_omega))


def n2_beta_from_chi3(chi_xxxx, background_index, reference_omega):
    """(n2 [m^2/W], beta_TPA [m/W]) of a complex chi_xxxx, the inverse of chi3_from_n2_beta."""
    chi_xxxx = complex(chi_xxxx)
    scale = 4.0 * EPS0 * C0 * float(background_index) ** 2 / 3.0
    return chi_xxxx.real / scale, -2.0 * float(reference_omega) * chi_xxxx.imag / (scale * C0)
