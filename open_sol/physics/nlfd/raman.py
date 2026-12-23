"""Raman part of a chi(3) medium of the NLFD-chi solver (numpy only, GUI-thread safe): the delayed-response tensor of a
glass or a cubic crystal, its value per mixing term and the stimulated Raman gain coefficient."""
# Convention (mixing.py header: exp(+j omega t), P_k = eps0 2^(1-n) sum over ordered signed source tuples). The slow
# response of the lattice to the product of two fields adds
#   P_i(t) = eps0 E_j(t) R_ijkl int_0^inf h(s) E_k(t - s) E_l(t - s) ds,   R_ijkl = R_jikl = R_ijlk = R_klij, int h = 1,
# i.e. for the ordered tuple (a, b, c) the value R_ijkl H(omega_b + omega_c), H of core.raman: slots b and c make the
# lattice vibrate, slot a scatters on it. The sum over the orderings is (number of orderings) x the mean over the three
# choices of slot a, with every tensor index moving along with its frequency; averaging the indices alone
# (tensors.symmetrize_sources) is right only while H is the same for every pair. Pairs:
#   - sources w1, w2, -w3 -> w1 + w2 - w3 (SPM, XPM, FWM): slot a = w1: H(w2 - w3); a = w2: H(w1 - w3); a = -w3: H(w1 +
#     w2) ~ 0, dropped (rotating wave: the lattice does not follow an optical frequency). SPM: (2 / 3) R_iiii.
#   - three plain sources and their back-action (THG, TFG): sum frequencies only, no Raman part.
# The rule is the same for every term of one interaction (an interaction of two photons in, two out has only such
# terms), so over all channels k of one cell, with A_v(Omega) = sum over channel pairs a - b = Omega of R^v_kl E_k,a
# conj(E_l,b) (R = sum_v R^v R^v): sum_k conj(E_k) . P_k ~ sum_Omega H(Omega) |A(Omega)|^2, H(-Omega) = conj H(Omega):
#   sum_k W_k / omega_k = 0 (photon number kept) and -sum_k W_k = sum_Omega>0 Omega (-Im H) |A|^2 >= 0 (heat of the
# lattice). XPM alone keeps both signs too: Im H < 0 at Omega > 0, so the higher frequency loses and the lower gains.
#
# Glass: R_ijkl = R0 [(1 - d) delta_ij delta_kl + (d / 2) (delta_ik delta_jl + delta_il delta_jk)]: d = 0 is P ~ E (h *
# (E . E)), d the depolarised share (one H for both parts: an approximation; crossed polarisations gain d / 2 of
# parallel ones). R0 = (3 / 2) f_R Re chi_xxxx, and the instantaneous tensor keeps (1 - f_R) Re chi_xxxx + j Im
# chi_xxxx, so the SPM value, hence n2, is the total one. XPM of parallel fields: 1 - f_R + f_R (1 + H) / 2.
#
# Cubic crystal of the diamond structure: one threefold phonon, R^v_ij = |epsilon_ijv| in crystal axes, R_ijkl = X0
# sum_v R^v_ij R^v_kl. Added to the given chi(3): along a cube axis R_iiii = 0, so n2 of that direction stays; along
# <110> the static part (H(0) = 1) adds (2 / 3) X0.
#
# Gain: a wave at omega_s in the light I_p of a parallel or crossed pump has dI_s / dz = g I_p I_s,
#   g = 3 omega_s Im chi / (n_s n_p eps0 c^2),   chi = the XPM term's value (P_s = (6 / 4) eps0 chi |E_p|^2 E_s).
# At line centre H(-Omega_R) = j Omega_R / Gamma, so the line of gain g_R (unit Raman efficiency (e_s R e_p)^2) at
# omega_s has X0 = g_R n^2 eps0 c^2 Gamma / (omega_s Omega_R).
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import C0, EPS0
from ...core.raman import raman_line_times, raman_spectrum
from .tensors import rotate_tensor

_DELTA = np.eye(3)
MILLER_RAMAN_MESSAGE = ("Miller's rule scales the instantaneous response with the linear one; it does not hold for the "
                        'Raman response of the lattice')
MILLER_RAMAN_CONSEQUENCE = 'the Raman part of every process takes the Miller factor of the instantaneous one'


@dataclass(frozen=True, eq=False)
class RamanResponse:
    """Delayed part of a chi(3) medium: real R_ijkl [m^2/V^2] in model axes (header symmetries) and the times
    (tau1, tau2) [s] of its oscillator (core.raman)."""
    tensor: np.ndarray
    times: tuple

    def __post_init__(self):
        tensor = np.asarray(self.tensor, dtype=np.float64)
        if tensor.shape != (3, 3, 3, 3):
            raise ValueError(f'a Raman tensor has shape (3, 3, 3, 3), got {tensor.shape}')
        scale = float(np.max(np.abs(tensor)))
        for permutation in ((1, 0, 2, 3), (0, 1, 3, 2), (2, 3, 0, 1)):
            if np.max(np.abs(tensor - np.transpose(tensor, permutation))) > 1e-12 * scale:
                raise ValueError('a Raman tensor R_ijkl must be symmetric in i, j, in k, l and under ij <-> kl (else '
                                 'the photon number is not kept)')
        raman_spectrum(0.0, self.times)
        object.__setattr__(self, 'tensor', tensor)

    def scaled(self, factor):
        """The response with its tensor x factor (n0^2 of an n2 medium)."""
        return RamanResponse(self.tensor * float(factor), self.times)

    def term_tensor(self, omega_1, omega_2, omega_conjugated):
        """(3, 3, 3, 3) complex value[i, j1, j2, j3] of the term w1 + w2 - w3 (slots in this order) [m^2/V^2]."""
        first, second = raman_spectrum([omega_2 - omega_conjugated, omega_1 - omega_conjugated], self.times)
        return (first * self.tensor + second * np.transpose(self.tensor, (0, 2, 1, 3))) / 3.0


def glass_raman(chi_xxxx_real, fraction, times, depolarized=0.0):
    """RamanResponse of an isotropic medium: `fraction` f_R of its total Re chi_xxxx [m^2/V^2] is delayed, `depolarized`
    d in [0, 1] of that in the depolarised form (header); None for f_R = 0."""
    if fraction == 0.0:
        return None
    parallel = np.einsum('ij,kl->ijkl', _DELTA, _DELTA)
    mixed = np.einsum('ik,jl->ijkl', _DELTA, _DELTA) + np.einsum('il,jk->ijkl', _DELTA, _DELTA)
    strength = 1.5 * float(fraction) * float(chi_xxxx_real)
    return RamanResponse(strength * ((1.0 - depolarized) * parallel + 0.5 * depolarized * mixed), tuple(times))


def crystal_raman(gain, stokes_omega, frequency, linewidth, rotation, index=1.0):
    """RamanResponse of a diamond-structure crystal: gain g_R [m/W] at line centre for a Stokes wave at stokes_omega
    [rad/s] (unit Raman efficiency), shift and full width [Hz], rotation crystal -> model axes, index n0."""
    static = (float(gain) * index ** 2 * EPS0 * C0 ** 2 * float(linewidth) / (float(stokes_omega) * float(frequency)))
    phonons = np.array([[[1.0 if len({i, j, v}) == 3 else 0.0 for j in range(3)] for i in range(3)] for v in range(3)])
    tensor = static * np.einsum('vij,vkl->ijkl', phonons, phonons)
    return RamanResponse(rotate_tensor(tensor, rotation), raman_line_times(frequency, linewidth))


def raman_gain(chi_imag, stokes_omega, index=1.0):
    """g [m/W] of a wave at stokes_omega [rad/s] from Im of its XPM value [m^2/V^2] (> 0 gain); index = the two waves'
    geometric mean index (a value for n0 = 1 of an n2 medium takes 1: n0^2 cancels)."""
    return 3.0 * float(stokes_omega) * float(chi_imag) / (index ** 2 * EPS0 * C0 ** 2)


def pair_gains(table, index=1.0):
    """[(lower channel index, higher channel index, difference [Hz], g [m/W])] of the XPM terms of a one-medium
    MixingTable: the largest |g| over field directions along the model axes; pairs of one frequency are left out."""
    channels = table.channels
    gains = []
    for term in table.terms:
        if term.process != 'XPM':
            continue
        slot = next(position for position, source in enumerate(term.sources) if source != (term.target, False)
                    and not source[1])
        lower, higher = channels[term.target], channels[term.sources[slot][0]]
        if not lower.omega < higher.omega:
            continue
        own = term.sources.index((term.target, False))
        values = [complex(value).imag for i, js, value in (term.parts[1] if term.parts is not None else ())
                  if js[own] == i and js[slot] == js[2]]
        gains.append((term.target, term.sources[slot][0], (higher.omega - lower.omega) / (2.0 * math.pi),
                      raman_gain(max(values, key=abs, default=0.0), lower.omega, index)))
    return gains
