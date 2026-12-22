"""Positive sums of Debye relaxations standing for the dielectric responses without a finite time-domain form over a
frequency band (host numpy; the Havriliak-Negami fit imports scipy lazily): a frequency-independent loss (eps_dc_loss)
and Cole-Cole / Cole-Davidson / Havriliak-Negami relaxations (relaxation_alpha != 0 or relaxation_beta != 1) of
core.dielectric_dispersion, for the auxiliary pole ODEs of electric_currents_transient (dispersion_transient.py). The
conventions are the AC solver's: exp(+j omega t), eps_r = ... - j eps'', H = 1 / (1 + (j omega tau)^(1 - alpha))^beta.
Every strength is positive, so the medium is passive at every frequency and in every time step, inside the band or not.

Band (DispersionFit): omega_low .. omega_high, with every term matched to a largest relative error `accuracy`.

Constant loss, per unit eps'': a loss flat in frequency is a uniform distribution of ln tau of density g = 2 / pi, and
its real part must fall by g per e-fold of omega (Kramers-Kronig), so eps' cannot also be constant (the AC solver keeps
it constant: the two agree at the reference frequency only). The distribution is sampled at nodes ln tau of spacing h
with strength g h each; the ripple of that sum relative to eps'' is 4 exp(-pi^2 / h) (the Fourier transform of
1 / (1 + j e^u) at 2 pi / h). The nodes left out beyond the slowest one tau_N add g h sum_m e^(-m h) / (j omega tau_N)
and its square in the band: one relaxation of strength g h coth(h / 2) at tau_N (e^h + 1) holds both orders, one at
tau_1 / (e^h + 1) those of the fastest side. The band edges then need no margin decades. Outside the band the loss falls
off. With eps_dc the permittivity at omega_ref: static eps_s = eps_dc + eps'' sum g_k x_k^2 / (1 + x_k^2), instantaneous
eps_inf = eps_dc - eps'' sum g_k / (1 + x_k^2), x_k = omega_ref tau_k.

Havriliak-Negami, per unit delta_eps: H is a positive distribution of relaxation times, so H ~ c + sum w_k / (1 + j
omega tau_k), c, w_k >= 0 fits it: non-negative least squares on nodes spaced h and aligned to tau (the Cole-Davidson
distribution ends there, a near-Debye one peaks there), of the relative errors of H and of its imaginary part (the loss)
in the band; h shrinks until the largest error meets the accuracy. c is the part faster than the band: it joins eps_inf.
The part slower than the band the fit leaves over (1 - c - sum w) becomes one relaxation so slow that it leaves no trace
in the band: the static value stays exactly eps_dc (c + sum w = 1), a stationary start is fully polarised, and later
than 1 / omega_low the response is bounded and monotonic but not the material's."""
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ...core.dielectric_dispersion import ElementDispersion, havriliak_negami
from ...core.model_check import reported_elsewhere
from .fields_ac import ACTIVE_POLE_TEXT

MAX_FIT_POLES = 64          # Debye relaxations per fitted term: each is a state per dof of its elements
MAX_FITTED_RELAXATIONS = 32   # distinct (tau, alpha, beta): one fit each, never one per element
MAX_REFINEMENTS = 14        # fits tried with a node spacing shrunk by SHRINK each
SHRINK = 0.85
_G = 2.0 / math.pi          # density of ln tau per unit eps''


@dataclass(frozen=True)
class DispersionFit:
    """Band of the fits: low, high [rad/s] (0 < low < high), accuracy (largest relative error in the band, (0, 0.1]) and
    reference [rad/s], where eps_dc is the permittivity of a constant-loss material (inside the band; 0: the geometric
    mean of the band, from which eps' departs least). ValueError otherwise."""
    low: float
    high: float
    accuracy: float = 0.01
    reference: float = 0.0

    def __post_init__(self):
        if not (math.isfinite(self.low) and math.isfinite(self.high) and 0.0 < self.low < self.high):
            raise ValueError(f'the dispersion fit needs a band 0 < low < high, got {frequency_text(self.low)} .. '
                             f'{frequency_text(self.high)}')
        if not 0.0 < self.accuracy <= 0.1:
            raise ValueError(f'the dispersion fit accuracy must lie in (0, 0.1], got {self.accuracy}')
        if self.reference and not self.low <= self.reference <= self.high:
            raise ValueError(f'the reference frequency {frequency_text(self.reference)} of the dispersion fit lies '
                             f'outside its band {self.band_text()}')

    @property
    def reference_omega(self) -> float:
        return float(self.reference) or math.sqrt(self.low * self.high)

    def band_text(self) -> str:
        return f'{frequency_text(self.low)} .. {frequency_text(self.high)}'

    def constant_loss(self) -> 'PoleSum':
        """Relaxations of the loss eps'' = 1 over the band (strengths per unit eps_dc_loss)."""
        centre = math.sqrt(self.low * self.high)
        unit = _constant_loss(self.high / self.low, self.accuracy)
        return PoleSum(unit.tau / centre, unit.strength, unit.error)

    def loss_shares(self) -> tuple:
        """(eps_s - eps_dc, eps_dc - eps_inf) per unit eps_dc_loss: eps_dc is the permittivity at the reference."""
        poles = self.constant_loss()
        x = self.reference_omega * poles.tau
        above = float((poles.strength / (1.0 + x * x)).sum())
        return float(poles.strength.sum()) - above, above

    def relaxation(self, tau, alpha, beta) -> 'PoleSum':
        """Relaxations of the Havriliak-Negami function over the band (strengths per unit delta_eps, sum <= 1)."""
        unit = _havriliak_negami(float(alpha), float(beta), self.low * tau, self.high * tau, self.accuracy)
        return PoleSum(unit.tau * tau, unit.strength, unit.error)


@dataclass(frozen=True, eq=False)
class PoleSum:
    """Debye relaxations tau [s] (K,), strength (K,) > 0 and the largest relative error of the fit measured in the
    band."""
    tau: np.ndarray
    strength: np.ndarray
    error: float

    def response(self, omega) -> np.ndarray:
        """sum strength / (1 + j omega tau), complex128 of omega's shape (n,)."""
        real, imag = _debye_parts(np.atleast_1d(np.asarray(omega, dtype=np.float64)), self.tau)
        return real @ self.strength + 1j * (imag @ self.strength)


def frequency_text(omega) -> str:
    return f'{omega / (2.0 * math.pi):.3g} Hz'


def _debye_parts(x, t) -> tuple:
    """Real and imaginary part (n_x, n_t) of 1 / (1 + j x t)."""
    product = x[:, None] * t[None, :]
    real = 1.0 / (1.0 + product * product)
    return real, -product * real


def _sample(low, high, spacing, per_node) -> np.ndarray:
    """Frequencies low .. high, `per_node` per node spacing (the ripple's period in ln omega)."""
    return np.geomspace(low, high, int(math.ceil(per_node * math.log(high / low) / spacing)) + 9)


def _frozen(tau, strength, error) -> PoleSum:
    for array in (tau, strength):
        array.setflags(write=False)
    return PoleSum(tau, strength, float(error))


def _refuse(what, best, accuracy):
    reached = '' if best is None else (f': {best.tau.size} relaxations reach a largest relative error of '
                                       f'{best.error:.2g}')
    raise ValueError(f'{what} is not matched to {accuracy:g} by at most {MAX_FIT_POLES} Debye relaxations{reached}. '
                     'Narrow the band or loosen the accuracy (settings fit_frequency_low / fit_frequency_high / '
                     'fit_accuracy)')


@lru_cache(maxsize=64)
def _constant_loss(ratio, accuracy) -> PoleSum:
    """constant_loss of the band ratio^(-1/2) .. ratio^(1/2) (module header). Error: the largest deviation of eps'' from
    1 and of eps' from its logarithmic law, both relative to eps''."""
    edge = math.sqrt(ratio)
    spacing = math.pi ** 2 / math.log(16.0 / accuracy)   # the ripple at a quarter of the accuracy
    best = None
    for _ in range(MAX_REFINEMENTS):
        growth = math.exp(spacing)
        # the tail relaxation's error is third order in z = 1 / (omega tau_N); the slowest node: omega_low tau_N = 1 / z
        third = 1.0 / (growth ** 3 - 1.0) - 1.0 / ((growth - 1.0) * (growth + 1.0) ** 2)
        margin = min(1.0, (0.5 * accuracy / (_G * spacing * third)) ** (1.0 / 3.0))
        count = int(math.ceil(math.log(ratio / margin ** 2) / spacing)) + 1
        nodes = np.exp(spacing * (np.arange(count) - 0.5 * (count - 1)))
        tail = _G * spacing * (growth + 1.0) / (growth - 1.0)
        tau = np.concatenate(([nodes[0] / (growth + 1.0)], nodes, [nodes[-1] * (growth + 1.0)]))
        strength = np.concatenate(([tail], np.full(count, _G * spacing), [tail]))
        if tau.size > MAX_FIT_POLES:
            break
        x = np.append(_sample(1.0 / edge, edge, spacing, 16), 1.0)
        response = PoleSum(tau, strength, 0.0).response(x)
        slope = response.real - response.real[-1] + _G * np.log(x)
        error = max(np.abs(response.imag + 1.0).max(), np.abs(slope).max())
        if best is None or error < best.error:
            best = _frozen(tau, strength, error)
        if best.error <= accuracy:
            return best
        spacing *= SHRINK
    return _refuse('a constant dielectric loss (eps_dc_loss) over the band', best, accuracy)


@lru_cache(maxsize=256)
def _havriliak_negami(alpha, beta, low, high, accuracy) -> PoleSum:
    """relaxation of tau = 1 over the band low .. high [1] (module header). Error: the largest of |dH| / |H| and
    |d Im H| / |Im H|."""
    spacing = math.pi ** 2 / math.log(16.0 / accuracy)
    best = None
    for _ in range(MAX_REFINEMENTS):
        fitted = _fit_havriliak_negami(alpha, beta, low, high, accuracy, spacing)
        if fitted is not None and fitted.tau.size <= MAX_FIT_POLES and (best is None or fitted.error < best.error):
            best = fitted
        if best is not None and best.error <= accuracy:
            return best
        spacing *= SHRINK
    return _refuse(f'the relaxation with relaxation_alpha {alpha:g}, relaxation_beta {beta:g} over omega tau = '
                   f'{low:.3g} .. {high:.3g}', best, accuracy)


def _relaxation_target(alpha, beta, x) -> tuple:
    """(H, |H|, |Im H|) at omega tau = x."""
    target = havriliak_negami(1.0, x, alpha, beta)
    return target, np.abs(target), np.abs(target.imag)


def _fit_havriliak_negami(alpha, beta, low, high, accuracy, spacing):
    """One non-negative least squares fit at a node spacing (module header), None when it does not converge."""
    from scipy.optimize import nnls   # lazy: scipy is an optional import of the potential package
    first = math.floor(-math.log(high) / spacing) - 2
    last = math.ceil(-math.log(low) / spacing) + 2
    tau = np.exp(spacing * np.arange(first, last + 1, dtype=np.float64))
    x = _sample(low, high, spacing, 8)
    target, size, loss = _relaxation_target(alpha, beta, x)
    real, imag = _debye_parts(x, tau)
    rows = x.size
    static = 10.0 * math.sqrt(2.0 * rows)   # weight of the row c + sum w + slow = 1 (the last column: slow)
    matrix = np.zeros((2 * rows + 1, tau.size + 2))
    matrix[:rows, 0] = 1.0 / size
    matrix[:rows, 1:-1] = real / size[:, None]
    matrix[rows:2 * rows, 1:-1] = imag / loss[:, None]
    matrix[-1] = static
    values = np.concatenate((target.real / size, target.imag / loss, [static]))
    norms = np.linalg.norm(matrix, axis=0)
    try:
        solution, _ = nnls(matrix / norms, values, maxiter=50 * norms.size)
    except (RuntimeError, np.linalg.LinAlgError):   # the iteration limit, a singular passive set
        return None
    solution = solution / norms
    strength = solution[1:-1]
    total = float(solution[:-1].sum())
    if total > 1.0:
        strength = strength / total
    slow = max(0.0, 1.0 - total)
    influence = strength * np.maximum((np.hypot(real - 1.0, imag) / size[:, None]).max(axis=0),
                                      (-imag / loss[:, None]).max(axis=0))
    kept = influence > 1e-3 * accuracy   # a relaxation without influence in the band joins c
    tau, strength = tau[kept], strength[kept]
    if slow > 0.05 * accuracy * size.min():   # else it joins c: below the accuracy
        slowest = slow / (0.05 * accuracy * low * loss[0])   # its Im H at omega_low: 0.05 accuracy of the loss
        tau, strength = np.append(tau, max(slowest, 1.0 / low)), np.append(strength, slow)
    if not tau.size:
        return None
    x = _sample(low, high, spacing, 16)
    target, size, loss = _relaxation_target(alpha, beta, x)
    deviation = 1.0 - strength.sum() + PoleSum(tau, strength, 0.0).response(x) - target
    return _frozen(tau, strength, max((np.abs(deviation) / size).max(), (np.abs(deviation.imag) / loss).max()))


@dataclass(frozen=True, eq=False)
class FittedPoles:
    """The relaxations `poles` (PoleSum) on elements (sorted int64 (m,)), their strengths times scale (m,) (eps_dc_loss
    or relaxation_delta_eps per element); label names the term (unique per fit)."""
    elements: np.ndarray
    scale: np.ndarray
    poles: PoleSum
    label: str


def fit_dispersion(dispersion, fit, label) -> tuple:
    """(the ElementDispersion without its fitted parts, the FittedPoles, (n,) eps_dc - eps_inf of the fitted parts, one
    text per fit) of an ElementDispersion: eps_dc_loss and the relaxations with alpha != 0 or beta != 1 fitted over the
    DispersionFit `fit`, one fit for all lossy elements and one per distinct (tau, alpha, beta) (the strengths may vary
    per element); everything else is exact and passes through. ValueError for a negative loss or strength (active
    medium), for more than MAX_FITTED_RELAXATIONS distinct relaxations and where a fit misses the accuracy."""
    drop = np.zeros(dispersion.n)
    fitted, notes = [], []
    loss = dispersion.eps_loss
    if loss is not None and loss.any():
        if (loss < 0.0).any():
            raise ValueError(f'{label}: {ACTIVE_POLE_TEXT}')
        elements = np.flatnonzero(loss)
        poles = fit.constant_loss()
        below, above = fit.loss_shares()
        fitted.append(FittedPoles(elements, loss[elements], poles, 'constant loss'))
        drop += above * loss
        notes.append(loss_text(fit, poles, below, above))
    relaxation = dispersion.relaxation
    if relaxation is not None:
        delta, tau, alpha, beta = relaxation
        fractional = np.flatnonzero((delta != 0.0) & ((alpha != 0.0) | (beta != 1.0)))
        if fractional.size:
            if (delta[fractional] < 0.0).any():
                raise ValueError(f'{label}: {ACTIVE_POLE_TEXT}')
            sets, group = np.unique(np.column_stack([values[fractional] for values in (tau, alpha, beta)]), axis=0,
                                    return_inverse=True)
            if len(sets) > MAX_FITTED_RELAXATIONS:
                raise ValueError(f'{label}: {len(sets)} different (relaxation_tau, relaxation_alpha, relaxation_beta) '
                                 f'in the elements, at most {MAX_FITTED_RELAXATIONS} are fitted (each is a set of '
                                 'relaxations of its own): give each material one value; only relaxation_delta_eps may '
                                 'vary freely')
            group = np.asarray(group).reshape(-1)
            for number, values in enumerate(sets):
                elements = fractional[group == number]
                poles = fit.relaxation(*(float(value) for value in values))
                fitted.append(FittedPoles(elements, delta[elements], poles, f'fitted relaxation {number + 1}'))
                drop[elements] += float(poles.strength.sum()) * delta[elements]
                notes.append(relaxation_text(fit, poles, *values))
            delta = delta.copy()
            delta[fractional] = 0.0
            relaxation = (delta, tau, alpha, beta)
    if not fitted:
        return dispersion, (), drop, ()
    regions = []
    for elements, terms in dispersion.poles:
        mask = np.zeros(dispersion.n, dtype=bool)
        mask[elements] = True
        regions.append((mask, terms))
    exact = ElementDispersion(dispersion.active, relaxation=relaxation, drude_tau=dispersion.drude_tau, poles=regions,
                              label=dispersion.label, model_check=reported_elsewhere())
    return exact, tuple(fitted), drop, tuple(notes)


def loss_text(fit, poles, below, above) -> str:
    """What a fitted eps_dc_loss is replaced by (validation, build log)."""
    return (f'eps_dc_loss runs as {poles.tau.size} Debye relaxations over {fit.band_text()} (largest deviation '
            f'{poles.error:.2g} of eps_dc_loss; outside the band the loss falls off). A constant loss needs a '
            f'permittivity that falls with frequency: it is eps_dc at {frequency_text(fit.reference_omega)}, eps_dc + '
            f'{below:.3g} eps_dc_loss at rest and eps_dc - {above:.3g} eps_dc_loss instantaneously '
            '(electric_currents_ac keeps eps_dc at every frequency)')


def relaxation_text(fit, poles, tau, alpha, beta) -> str:
    """What a fitted Havriliak-Negami relaxation is replaced by (validation, build log)."""
    return (f'the relaxation with relaxation_tau {tau:.3g} s, relaxation_alpha {alpha:.3g}, relaxation_beta {beta:.3g} '
            f'runs as {poles.tau.size} Debye relaxations over {fit.band_text()} (largest relative error '
            f'{poles.error:.2g} of the relaxation and of its loss; the static permittivity stays eps_dc, '
            f'{1.0 - float(poles.strength.sum()):.3g} relaxation_delta_eps faster than the band is instantaneous)')
