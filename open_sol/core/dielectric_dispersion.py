"""Dielectric dispersion models of the quasi-static electric types: complex relative permittivity eps_r(omega) and
complex conductivity sigma(omega) (Havriliak-Negami / Cole-Cole / Debye relaxation, Debye and Lorentz pole lists, a
constant loss, Drude carriers) in the exp(+j omega t) convention, pure numpy, vectorised over elements.

Passive media have Im eps_r <= 0 and Re sigma >= 0 for omega >= 0: a negative strength, loss or Lorentz damping is
refused unless model_check overrides it (core.model_check; every formula holds for it, the medium has gain). The
admittivity is Y = sigma(omega) + j omega eps0 eps_r(omega), so the loss density of peak phasors is Re(Y) |E|^2 / 2 =
(Re sigma + omega eps0 (-Im eps_r)) |E|^2 / 2.

  eps_r(omega) = eps_s - j eps_loss + delta (H(omega) - 1) + sum_k delta_k (D_k(omega) - 1)
                 + sum_l delta_l (L_l(omega) - 1)
  H   = 1 / (1 + (j omega tau)^(1 - alpha))^beta   Havriliak-Negami (0 <= alpha < 1, 0 < beta <= 1, tau > 0): Debye
                                                   alpha = 0, beta = 1; Cole-Cole beta = 1; Cole-Davidson alpha = 0
  D_k = 1 / (1 + j omega tau_k)                    Debye poles (delta_k, tau_k)
  L_l = omega_0^2 / (omega_0^2 - omega^2 + j omega gamma)   Lorentz poles (delta_l, omega_0, gamma) [rad/s]
  sigma(omega) = sigma_dc / (1 + j omega tau_D)    Drude carriers; from a plasma frequency omega_p and a collision
                                                   rate gamma_D: sigma_dc = eps0 omega_p^2 / gamma_D, tau_D = 1 /
                                                   gamma_D

Every response is 1 at omega = 0, so eps_s is the static permittivity (the material's eps_dc, what the DC types use)
and eps_inf = eps_s - delta - sum delta_k - sum delta_l (callers check it > 0: `ElementDispersion.strength`). A static
conductivity is -j sigma_dc / (omega eps0) of the total permittivity (`total_permittivity`).

Time domain (physics/potential/dispersion_transient.py, auxiliary polarisations around eps_inf): each Debye pole is
tau_k dP_k/dt + P_k = eps0 delta_k E, each Lorentz pole d2P/dt2 + gamma dP/dt + omega_0^2 P = eps0 delta omega_0^2 E.
`PoleTerms` keeps them as lists and `ElementDispersion.debye_relaxation` returns the per-element relaxation as one Debye
pole (alpha 0, beta 1 only); fractional Cole-Cole / Havriliak-Negami terms have no finite pole form."""
import math

import numpy as np

from .constants import EPS0
from .model_check import STRICT

ACTIVE_MEDIUM_CONSEQUENCE = ('the value is used as given: the medium can have gain, so its dielectric losses can be '
                             'negative and resonances may not settle; losses and heat sources are unreliable')
DEBYE_POLE_COLUMNS = (('delta_eps', '1'), ('tau', 's'))
LORENTZ_POLE_COLUMNS = (('delta_eps', '1'), ('omega_0', 'rad/s'), ('gamma', 'rad/s'))


def _omega(omega) -> float:
    omega = float(omega)
    if not (math.isfinite(omega) and omega >= 0.0):
        raise ValueError(f'dielectric dispersion needs a finite angular frequency omega >= 0 [rad/s], got {omega!r}')
    return omega


def havriliak_negami(omega, tau, alpha=0.0, beta=1.0):
    """1 / (1 + (j omega tau)^(1 - alpha))^beta, complex128 broadcast over tau / alpha / beta: the normalised relaxation
    (1 at omega = 0, -> 0 far above 1 / tau). (j x)^(1 - alpha) is x^(1 - alpha) e^(j pi (1 - alpha) / 2) (exact at
    x = 0); the base then has a positive real part, so ^(-beta) is the principal power."""
    omega = _omega(omega)
    exponent = 1.0 - np.asarray(alpha, dtype=np.float64)
    scaled = (omega * np.asarray(tau, dtype=np.float64)) ** exponent
    base = 1.0 + scaled * np.exp(0.5j * math.pi * exponent)
    return base ** (-np.asarray(beta, dtype=np.float64))


def debye(omega, tau):
    """1 / (1 + j omega tau), complex128 broadcast over tau."""
    return 1.0 / (1.0 + 1j * _omega(omega) * np.asarray(tau, dtype=np.float64))


def lorentz(omega, omega_0, gamma):
    """omega_0^2 / (omega_0^2 - omega^2 + j omega gamma), complex128 broadcast (inf at an undamped resonance)."""
    omega = _omega(omega)
    square = np.asarray(omega_0, dtype=np.float64) ** 2
    return square / (square - omega * omega + 1j * omega * np.asarray(gamma, dtype=np.float64))


def drude_factor(omega, tau):
    """sigma(omega) / sigma_dc = 1 / (1 + j omega tau_D) of Drude carriers (tau_D = 0: a frequency-independent
    conductor)."""
    return debye(omega, tau)


def relative_permittivity(omega, eps_static, *, eps_loss=0.0, relaxation=None, poles=None):
    """Complex eps_r(omega) (module formula) of one material or broadcast arrays: eps_static, eps_loss, relaxation
    (delta, tau, alpha, beta) or None, poles a PoleTerms or None. No range checks (ElementDispersion / PoleTerms
    check theirs)."""
    value = np.asarray(eps_static, dtype=np.float64) - 1j * np.asarray(eps_loss, dtype=np.float64)
    if relaxation is not None:
        delta, tau, alpha, beta = relaxation
        value = value + np.asarray(delta, dtype=np.float64) * (havriliak_negami(omega, tau, alpha, beta) - 1.0)
    if poles is not None:
        value = value + poles.shift(omega)
    return value


def total_permittivity(omega, eps_r, sigma):
    """eps_r(omega) + sigma(omega) / (j omega eps0): the relative permittivity with the conduction folded in (omega >
    0; ValueError at 0, where a conductor's is infinite)."""
    omega = _omega(omega)
    if omega == 0.0:
        raise ValueError('total_permittivity needs omega > 0 (a conductor is an infinite permittivity at DC)')
    return np.asarray(eps_r) + np.asarray(sigma) / (1j * omega * EPS0)


def _floats(rows, width, what, label) -> tuple:
    rows = () if rows is None else rows
    converted = []
    for index, row in enumerate(rows):
        values = tuple(float(value) for value in row)
        if len(values) != width:
            raise ValueError(f'{label}: {what} row {index + 1} needs {width} values, got {len(values)}')
        converted.append(values)
    return tuple(converted)


class PoleTerms:
    """Debye poles ((delta_eps, tau [s]), ...) and Lorentz poles ((delta_eps, omega_0 [rad/s], gamma [rad/s]), ...)
    of one material as builtin float tuples: finite, tau > 0, omega_0 > 0 (ValueError naming `label` otherwise; an
    undamped Lorentz pole is infinite at its resonance); delta_eps < 0 or gamma < 0 goes to model_check.refuse."""

    def __init__(self, debye_poles=(), lorentz_poles=(), label='dispersion poles', model_check=STRICT):
        self.label = label
        self.debye = _floats(debye_poles, 2, 'Debye pole', label)
        self.lorentz = _floats(lorentz_poles, 3, 'Lorentz pole', label)
        for index, (delta, tau) in enumerate(self.debye):
            text = (f'{label}: Debye pole {index + 1} needs delta_eps >= 0 and tau > 0 (finite), got ({delta:g}, '
                    f'{tau:g})')
            if not (math.isfinite(delta) and math.isfinite(tau) and tau > 0.0):
                raise ValueError(text)
            if delta < 0.0:
                model_check.refuse(text, ACTIVE_MEDIUM_CONSEQUENCE)
        for index, (delta, omega_0, gamma) in enumerate(self.lorentz):
            text = (f'{label}: Lorentz pole {index + 1} needs delta_eps >= 0, omega_0 > 0 and gamma >= 0 (finite), '
                    f'got ({delta:g}, {omega_0:g}, {gamma:g})')
            if not (math.isfinite(delta) and math.isfinite(omega_0) and omega_0 > 0.0 and math.isfinite(gamma)):
                raise ValueError(text)
            if delta < 0.0 or gamma < 0.0:
                model_check.refuse(text, ACTIVE_MEDIUM_CONSEQUENCE)

    @property
    def empty(self) -> bool:
        return not (self.debye or self.lorentz)

    @property
    def strength(self) -> float:
        """Sum of the poles' delta_eps: eps_s - eps_inf of these terms."""
        return float(sum(row[0] for row in self.debye) + sum(row[0] for row in self.lorentz))

    def shift(self, omega) -> complex:
        """sum delta (R(omega) - 1) over the poles: what they add to eps_r at omega (0 at omega = 0)."""
        total = 0j
        for delta, tau in self.debye:
            total += delta * (complex(debye(omega, tau)) - 1.0)
        for delta, omega_0, gamma in self.lorentz:
            total += delta * (complex(lorentz(omega, omega_0, gamma)) - 1.0)
        return total


def _element_values(values, n, what, label) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size != n:
        raise ValueError(f'{label}: {what} has {array.size} values, expected one per element ({n})')
    return array


class ElementDispersion:
    """Dispersion of n elements: per-element arrays (the solver's material arrays on the host) and the pole terms of
    material regions, checked on the `active` (n,) bool elements (ValueError naming `label`): eps_loss (n,) finite
    >= 0 or None; relaxation (delta, tau, alpha, beta), each (n,), or None (delta finite >= 0; where delta != 0: tau
    finite > 0, 0 <= alpha < 1, 0 < beta <= 1); a negative eps_loss or delta goes to model_check.refuse;
    drude_tau (n,) finite >= 0 or None; poles ((elements (n,) bool, PoleTerms), ...), each adding to its elements.
    Values off the active elements are ignored (shift / factor 0 / 1 there). The evaluation per frequency touches only
    the elements a term covers."""

    def __init__(self, active, *, eps_loss=None, relaxation=None, drude_tau=None, poles=(),
                 label='dielectric dispersion', model_check=STRICT):
        self.label = label
        self.active = np.asarray(active, dtype=bool).reshape(-1)
        n = self.n = self.active.size
        self.eps_loss = None
        if eps_loss is not None:
            loss = _element_values(eps_loss, n, 'the dielectric loss', label)
            text = f'{label}: the dielectric loss (imaginary permittivity) must be finite and >= 0'
            if not np.isfinite(loss[self.active]).all():
                raise ValueError(text)
            if not (loss[self.active] >= 0.0).all():
                model_check.refuse(f'{text} (smallest {float(loss[self.active].min()):g})', ACTIVE_MEDIUM_CONSEQUENCE,
                                   key=text)
            self.eps_loss = np.where(self.active, loss, 0.0)
        self.relaxation = None
        self._relaxing = np.zeros(0, dtype=np.int64)
        if relaxation is not None:
            delta, tau, alpha, beta = (_element_values(values, n, what, label) for values, what in
                                       zip(relaxation, ('relaxation delta_eps', 'relaxation tau', 'relaxation alpha',
                                                        'relaxation beta')))
            text = f'{label}: the relaxation strength delta_eps must be finite and >= 0'
            if not np.isfinite(delta[self.active]).all():
                raise ValueError(text)
            if not (delta[self.active] >= 0.0).all():
                model_check.refuse(f'{text} (smallest {float(delta[self.active].min()):g})', ACTIVE_MEDIUM_CONSEQUENCE,
                                   key=text)
            relaxing = np.flatnonzero(self.active & (delta != 0.0))
            tau_r, alpha_r, beta_r = tau[relaxing], alpha[relaxing], beta[relaxing]
            if not (np.isfinite(tau_r).all() and (tau_r > 0.0).all()):
                raise ValueError(f'{label}: the relaxation time tau must be finite and > 0 wherever the relaxation '
                                 f'strength delta_eps is not 0 (smallest {float(np.nanmin(tau_r)):g} s)')
            if not ((alpha_r >= 0.0) & (alpha_r < 1.0)).all():
                raise ValueError(f'{label}: the relaxation broadening alpha must lie in [0, 1) (Cole-Cole / '
                                 'Havriliak-Negami; 0 = Debye)')
            if not ((beta_r > 0.0) & (beta_r <= 1.0)).all():
                raise ValueError(f'{label}: the relaxation asymmetry beta must lie in (0, 1] (Havriliak-Negami / '
                                 'Cole-Davidson; 1 = Debye or Cole-Cole)')
            self.relaxation = (np.where(self.active, delta, 0.0), tau, alpha, beta)
            self._relaxing = relaxing
        self.drude_tau = None
        self._drude = np.zeros(0, dtype=np.int64)
        if drude_tau is not None:
            times = _element_values(drude_tau, n, 'the Drude collision time', label)
            if not (np.isfinite(times[self.active]).all() and (times[self.active] >= 0.0).all()):
                raise ValueError(f'{label}: the Drude collision time must be finite and >= 0')
            self.drude_tau = times
            self._drude = np.flatnonzero(self.active & (times > 0.0))
        self.poles = []
        for elements, terms in poles:
            if not isinstance(terms, PoleTerms):
                raise TypeError(f'{label}: poles need PoleTerms, got {type(terms).__name__}')
            indices = np.flatnonzero(np.asarray(elements, dtype=bool).reshape(-1) & self.active)
            if indices.size and not terms.empty:
                self.poles.append((indices, terms))

    @property
    def empty(self) -> bool:
        """No term on any active element: eps_r = eps_s and sigma = sigma_dc."""
        return (self.eps_loss is None or not self.eps_loss.any()) and not (
            self._relaxing.size or self._drude.size or self.poles)

    def strength(self) -> np.ndarray:
        """(n,) eps_s - eps_inf: the relaxation delta_eps plus the poles' delta_eps (0 off the active elements)."""
        total = np.zeros(self.n)
        if self.relaxation is not None:
            total += self.relaxation[0]
        for indices, terms in self.poles:
            total[indices] += terms.strength
        return total

    def permittivity_shift(self, omega) -> np.ndarray:
        """(n,) complex128 eps_r(omega) - eps_s (0 off the active elements; -j eps_loss at omega = 0)."""
        shift = np.zeros(self.n, dtype=np.complex128)
        if self.eps_loss is not None:
            shift -= 1j * self.eps_loss
        if self._relaxing.size:
            delta, tau, alpha, beta = (values[self._relaxing] for values in self.relaxation)
            shift[self._relaxing] += delta * (havriliak_negami(omega, tau, alpha, beta) - 1.0)
        for indices, terms in self.poles:
            shift[indices] += terms.shift(omega)
        return shift

    def conductivity_factor(self, omega):
        """(n,) complex128 sigma(omega) / sigma_dc (Drude elements 1 / (1 + j omega tau_D), else 1), None without a
        Drude element."""
        if not self._drude.size:
            return None
        factor = np.ones(self.n, dtype=np.complex128)
        factor[self._drude] = drude_factor(omega, self.drude_tau[self._drude])
        return factor

    def debye_relaxation(self) -> tuple:
        """(delta, tau) (n,) of the per-element relaxation as one Debye pole (zeros without one), for a time-domain
        auxiliary polarisation; ValueError where alpha != 0 or beta != 1 (no finite pole form)."""
        if self.relaxation is None:
            return np.zeros(self.n), np.zeros(self.n)
        delta, tau, alpha, beta = self.relaxation
        fractional = self._relaxing[(alpha[self._relaxing] != 0.0) | (beta[self._relaxing] != 1.0)]
        if fractional.size:
            raise ValueError(f'{self.label}: {fractional.size} elements relax with alpha != 0 or beta != 1 '
                             '(Cole-Cole / Havriliak-Negami): no Debye pole form')
        return delta, np.where(delta != 0.0, tau, 0.0)
