"""WKB tunnelling kernel of drift_diffusion (numpy float64, stateless): closed-form segment integrals of the one-band
(sqrt(V - E)) and Kane two-band (sqrt((E - E_v)(E_c - E) / E_g)) decay constants on piecewise-linear band profiles,
the thermionic-field transmission factor of a barrier (Gauss-Legendre over energy) and the Kane uniform-field limit.
Energies in eV (volts), lengths in m; no state, no core access (nonlocal_tunneling.py builds the profiles)."""
import math

import numpy as np

from ...core.constants import ELEMENTARY_CHARGE, HBAR
from .carrier_models import ELECTRON_MASS

GAUSS_NODES = 48             # Gauss-Legendre nodes of the energy integral (substitution t = t_top - s^2)
SPIN_DEGENERACY = 2.0        # g of the non-local band-to-band rate
_FLAT_FRACTION = 1e-6        # |dy| / E_g below which a two-band segment is integrated at its midpoint
_EXP_LIMIT = 700.0
_NODES = None                # cached (nodes, weights) of leggauss(GAUSS_NODES) on [-1, 1]


def gauss_legendre():
    """(nodes, weights) of the GAUSS_NODES-point Gauss-Legendre rule on [-1, 1] (computed once)."""
    global _NODES
    if _NODES is None:
        _NODES = np.polynomial.legendre.leggauss(GAUSS_NODES)
    return _NODES


def kappa_prefactor(mass_ratio):
    """sqrt(2 m q) / hbar [1 / (m sqrt(eV))] of a mass m = mass_ratio m_0: kappa = prefactor sqrt(V - E [eV])."""
    return math.sqrt(2.0 * float(mass_ratio) * ELECTRON_MASS * ELEMENTARY_CHARGE) / HBAR


def one_band_action(start, end, length, energy):
    """Integral of sqrt((V(x) - E)_+) dx [sqrt(eV) m] over linear segments V: start -> end [eV] of `length` [m]
    (broadcast): 2 d ((V2 - E)_+^1.5 - (V1 - E)_+^1.5) / (3 (V2 - V1)), written as (a^2 + a b + b^2) / (a + b) when both
    ends are above E (no cancellation on flat segments; exact sqrt(V - E) d there)."""
    s1, s2 = start - energy, end - energy
    a, b = np.sqrt(np.maximum(s1, 0.0)), np.sqrt(np.maximum(s2, 0.0))
    both = (s1 > 0.0) & (s2 > 0.0)
    total = a + b
    inside = (a * a + a * b + b * b) / np.where(total > 0.0, total, 1.0)
    span = s2 - s1
    crossing = (b * b * b - a * a * a) / np.where(span != 0.0, span, 1.0)   # one end at or below E: |span| > the other
    return (2.0 / 3.0) * length * np.where(both, inside, crossing)


def _two_band_antiderivatives(y, gap):
    """(int sqrt(y (G - y)) dy, int dy / sqrt(y (G - y))) at y clipped to [0, G] (arcsin forms, 0 at y = G / 2)."""
    y = np.clip(y, 0.0, gap)
    root = np.sqrt(np.maximum(y * (gap - y), 0.0))
    angle = np.arcsin(np.clip((2.0 * y - gap) / gap, -1.0, 1.0))
    return 0.25 * (2.0 * y - gap) * root + 0.125 * gap * gap * angle, angle


def two_band_integrals(start, end, length, gap, energy):
    """Per linear valence-edge segment E_v: start -> end [eV] of `length` [m] with band gap `gap` [eV] (E_c = E_v + gap),
    at energy E: (int sqrt(y (G - y) / G) dx [sqrt(eV) m], int sqrt(G / (y (G - y))) dx [m / sqrt(eV)]) over the part
    inside the gap, y = E - E_v in (0, G). Arcsin closed forms; a segment with |dy| < _FLAT_FRACTION G at its midpoint.
    The decay constant is kappa = 2 sqrt(m_r q) / hbar sqrt(y (G - y) / G)."""
    y1, y2 = energy - start, energy - end
    span = y2 - y1
    flat = np.abs(span) < _FLAT_FRACTION * gap
    area_2, angle_2 = _two_band_antiderivatives(y2, gap)
    area_1, angle_1 = _two_band_antiderivatives(y1, gap)
    scale = length / np.where(flat, 1.0, span)
    middle = 0.5 * (y1 + y2)
    in_gap = (middle > 0.0) & (middle < gap)
    product = np.where(in_gap, middle * (gap - middle), 1.0)
    root_gap = np.sqrt(gap)
    action = np.where(flat, np.where(in_gap, np.sqrt(product) * length, 0.0), scale * (area_2 - area_1)) / root_gap
    inverse = np.where(flat, np.where(in_gap, length / np.sqrt(product), 0.0), scale * (angle_2 - angle_1)) * root_gap
    return action, inverse


def kane_limit(reduced_mass_ratio, gap):
    """(A [1/(m s V^2)], B [V/m]) of the uniform-field limit G = A F^2 exp(-B / F) of the non-local two-band rate:
    A = q^2 sqrt(m_r) / (18 pi hbar^2 sqrt(E_g)), B = pi sqrt(m_r) E_g^1.5 / (2 hbar q) (E_g [eV], m_r = ratio m_0)."""
    mass = float(reduced_mass_ratio) * ELECTRON_MASS
    energy = float(gap) * ELEMENTARY_CHARGE
    prefactor = ELEMENTARY_CHARGE ** 2 * math.sqrt(mass) / (18.0 * math.pi * HBAR ** 2 * math.sqrt(energy))
    return prefactor, math.pi * math.sqrt(mass) * energy ** 1.5 / (2.0 * HBAR * ELEMENTARY_CHARGE)


def two_band_rate(slope, action, inverse, reduced_mass_ratio):
    """Non-local band-to-band rate per unit occupation difference [1/(m^3 s)] of a path: (g pi / 36 h) |dE_v / dx| exp(-2
    I_kappa) / I_1 with slope |dE_v / dx| [eV/m] at the start and the two_band_integrals sums `action`, `inverse` (0
    where inverse is 0: no path). Uniform field: kane_limit exactly."""
    root = math.sqrt(float(reduced_mass_ratio) * ELECTRON_MASS * ELEMENTARY_CHARGE)
    i_kappa = 2.0 * root / HBAR * action
    i_one = HBAR / (2.0 * root) * inverse
    usable = i_one > 0.0
    # g pi / (36 h) with h = 2 pi HBAR: the kernel uses HBAR alone (constants.HBAR is the rounded CODATA value, 6e-10
    # off PLANCK / 2 pi), so the uniform-field rate equals kane_limit to round-off
    prefactor = SPIN_DEGENERACY / (72.0 * HBAR) * ELEMENTARY_CHARGE
    return np.where(usable, prefactor * slope * np.exp(-2.0 * i_kappa) / np.where(usable, i_one, 1.0), 0.0)


def barrier_transmission(start, end, length, valid, energy, prefactor):
    """WKB transmission exp(-2 prefactor int sqrt(V - E) dx) of paths at energies `energy` (..., Q) through segments
    (..., S) (start / end / length / valid broadcast as (..., 1, S)): each path runs from its first segment up to the
    first valid segment where V reaches E (0 when none before an invalid one: the path never leaves the barrier);
    prefactor (kappa_prefactor) broadcasts against the energies."""
    energy = energy[..., None]
    action = one_band_action(start, end, length, energy)
    closes = valid & (np.minimum(start, end) <= energy)
    first = np.argmax(closes, axis=-1)
    exits = np.any(closes, axis=-1)
    keep = np.arange(start.shape[-1]) <= first[..., None]
    total = np.sum(np.where(keep, action, 0.0), axis=-1)
    return np.where(exits, np.exp(-2.0 * prefactor * total), 0.0)


def transmission_factor(start, end, length, valid, top, bottom, thermal, prefactor):
    """(delta, bottom share) of barriers (n, S) of segments from the barrier top: delta = e^t_top Theta, Theta = int_0^
    t_top T e^-t dt (t = (E - bottom) / kT, t_top = (top - bottom) / kT), i.e. the tunnelling current below the top
    relative to the thermionic one over it (Boltzmann supply above `bottom`). Substitution t = t_top - s^2 (smooth at
    the top), GAUSS_NODES Gauss-Legendre nodes in s. bottom share: the integrand at the lowest node over its largest
    (truncation diagnostic). top, bottom [eV] per barrier; thermal = k T / q [V] and prefactor (kappa_prefactor
    of the tunnelling mass): scalar or per barrier."""
    nodes, weights = gauss_legendre()
    prefactor = np.reshape(np.broadcast_to(np.asarray(prefactor, dtype=np.float64), np.shape(top)), (-1, 1))
    t_top = np.clip((top - bottom) / thermal, 0.0, _EXP_LIMIT)
    reach = np.sqrt(t_top)[:, None]
    s = 0.5 * reach * (nodes[None, :] + 1.0)                      # (n, Q), ascending: s -> reach is the bottom
    energy = top[:, None] - np.reshape(thermal, (-1, 1)) * s * s
    transmission = barrier_transmission(start[:, None, :], end[:, None, :], length[:, None, :], valid[:, None, :],
                                        energy, prefactor)
    integrand = 2.0 * s * transmission * np.exp(s * s)
    delta = 0.5 * reach[:, 0] * (integrand @ weights)
    largest = np.max(integrand, axis=1)
    share = np.where(largest > 0.0, integrand[:, -1] / np.where(largest > 0.0, largest, 1.0), 0.0)
    return delta, share
