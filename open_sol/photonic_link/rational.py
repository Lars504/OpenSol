"""Rational approximation of a frequency response by few stable poles (host numpy), for programs that take a network and
not a table: the electro-optic response and the input admittance of a travelling-wave electrode in a Verilog-A module.

    H(s) = constant + sum_k r_k / (s - p_k),   s = j 2 pi f,   Re p_k < 0, complex p_k and r_k in conjugate pairs

Vector fitting (Gustavsen and Semlyen, IEEE Trans. Power Delivery 14, 1052 (1999)): with fixed poles q_k the linear
least-squares problem H(s) sigma(s) = c + sum_k a_k / (s - q_k), sigma(s) = 1 + sum_k b_k / (s - q_k), gives the zeros
of sigma as the next poles; poles of the right half plane are mirrored into the left one. After the last round the
residues are fitted alone, with the value at 0 Hz held exactly. The number of poles grows until the error between and at
the samples is within the tolerance. A long delay needs many poles (about one pair per turn of phase over the band). A
response that is not causal stays off by percents however many poles it gets: a line whose resistance grows as sqrt(f)
beside a constant inductance (the skin effect adds R / omega to L) is one."""
import math
from dataclasses import dataclass

import numpy as np

from ..core.model_check import SCRIPT_STRICT
from .signals import not_negative, positive

_SAMPLES = 401                           # frequencies of the fit over the band
_CHECKS = 1601                           # of the error, every fourth one a sample
_RELOCATIONS = 15                        # rounds of moving the poles
_BEYOND = np.geomspace(1.0, 1e3, 400)    # frequencies over the band where the fit must stay bounded (passive)
_OVERSHOOT = 1.1                         # largest value beyond the band over the largest inside
_LEAST_DAMPING = 1e-4                    # |Re p| over 2 pi highest: a relocated pole on the axis is moved off it


@dataclass(frozen=True, eq=False)
class RationalResponse:
    """H(f) of the module header, a response of module signals: poles (n,) [rad/s] and residues (n,) complex with every
    conjugate, constant; error: the largest |fit - given| over [0, highest] [Hz], delay [s] added to the given
    response before the fit (the drive acts that much later)."""
    poles: np.ndarray
    residues: np.ndarray
    constant: float = 0.0
    error: float = math.nan
    highest: float = math.nan
    delay: float = 0.0

    def __post_init__(self):
        poles, residues = np.asarray(self.poles, dtype=complex), np.asarray(self.residues, dtype=complex)
        if poles.ndim != 1 or residues.shape != poles.shape or not np.all(poles.real < 0.0):
            raise ValueError('RationalResponse: needs stable poles (n,) and a residue for each')
        if not np.allclose(np.sort_complex(poles), np.sort_complex(poles.conj()), rtol=1e-12, atol=0.0):
            raise ValueError('RationalResponse: complex poles must come in conjugate pairs')
        at_zero = residues / poles
        if abs(np.sum(at_zero.imag)) > 1e-9 * (np.sum(np.abs(at_zero)) + abs(self.constant)):
            raise ValueError('RationalResponse: the residues of a pair of poles must be conjugate')

    def __call__(self, frequency):
        s = 2j * math.pi * np.asarray(frequency, dtype=np.float64)
        return self.constant + np.sum(np.asarray(self.residues) / (s[..., None] - np.asarray(self.poles)), axis=-1)

    def sections(self) -> list:
        """(pole, residue) of every real pole and of one of each pair, that with Im p > 0."""
        return [(complex(pole), complex(residue)) for pole, residue in zip(self.poles, self.residues) if pole.imag >= 0]


def _basis(x, poles) -> np.ndarray:
    """(m, n) real-coefficient partial fractions at x (m,): 1 / (x - p) of a real pole; of a pair (p with Im p > 0
    once in `poles`) two columns, whose real coefficients c1, c2 stand for the residue c1 + j c2 at p."""
    columns = []
    for pole in poles:
        upper = 1.0 / (x - pole)
        if pole.imag == 0.0:
            columns.append(upper)
        else:
            lower = 1.0 / (x - pole.conjugate())
            columns += [upper + lower, 1j * (upper - lower)]
    return np.stack(columns, axis=1)


def _least_squares(matrix, values) -> np.ndarray:
    """Real solution of the complex equations, columns scaled to one."""
    matrix = np.concatenate([matrix.real, matrix.imag])
    scale = np.linalg.norm(matrix, axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    return np.linalg.lstsq(matrix / scale, np.concatenate([values.real, values.imag]), rcond=None)[0] / scale


def _relocated(x, values, poles, proper) -> list:
    """The zeros of sigma as new poles (module header): eigenvalues of A - b c^T, one real block per pole or pair."""
    basis = _basis(x, poles)
    count = basis.shape[1]
    columns = [basis] + ([np.ones((x.size, 1))] if proper else []) + [-values[:, None] * basis]
    zeros = _least_squares(np.concatenate(columns, axis=1), values)[-count:]
    matrix, drive, row = np.zeros((count, count)), np.zeros(count), 0
    for pole in poles:
        if pole.imag == 0.0:
            matrix[row, row], drive[row] = pole.real, 1.0
            row += 1
        else:
            matrix[row:row + 2, row:row + 2] = [[pole.real, pole.imag], [-pole.imag, pole.real]]
            drive[row] = 2.0
            row += 2
    found = np.linalg.eigvals(matrix - np.outer(drive, zeros))
    found = np.where(found.real > 0.0, -found.conj(), found)
    found = np.minimum(found.real, -_LEAST_DAMPING) + 1j * found.imag
    return [complex(pole) for pole in found if pole.imag >= 0.0]


def _fitted(x, values, count, proper):
    """(poles once per pair, their complex residues, constant) of the fit with `count` poles; x[0] = 0 is held."""
    pairs = count // 2
    poles = [complex(-0.3 * w, w) for w in np.linspace(1.0 / max(pairs, 1), 1.0, pairs)]
    poles += [complex(-0.5, 0.0)] * (count % 2)
    for _ in range(_RELOCATIONS):
        poles = _relocated(x, values, poles, proper)
    basis = _basis(x, poles)
    if proper:
        basis = np.concatenate([basis, np.ones((x.size, 1))], axis=1)
    held = basis[0].real                                                        # c . held = value at 0 Hz
    start = held * (values[0].real / (held @ held))
    free = np.linalg.qr(held[:, None], mode='complete')[0][:, 1:]
    coefficients = start + (free @ _least_squares(basis @ free, values - basis @ start) if free.shape[1] else 0.0)
    residues, row = [], 0
    for pole in poles:
        if pole.imag == 0.0:
            residues.append(complex(coefficients[row]))
            row += 1
        else:
            residues.append(complex(coefficients[row], coefficients[row + 1]))
            row += 2
    return poles, residues, float(coefficients[row]) if proper else 0.0


def rational_response(response, highest, tolerance=0.02, most_poles=12, delay=0.0, proper=False, passive=False,
                      model_check=SCRIPT_STRICT) -> RationalResponse:
    """RationalResponse of a response (function of f [Hz], real at 0 Hz) over [0, highest] [Hz] with as few poles as
    reach `tolerance`, the largest |error| over the largest |H| of the band; a larger one at most_poles is refused.
    delay [s] is added first: a response that leads (electrode faster than the light) is not causal without. proper:
    with a constant, the value at infinite frequency (admittances; a low-pass has none). passive: a
    constant is added until Re H >= 0 at every checked frequency up to 1000 x highest (an admittance that never feeds
    energy); it counts in the error, and the value at 0 Hz is then off by it."""
    highest, tolerance = positive('highest', highest, 'Hz'), positive('tolerance', tolerance)
    delay = not_negative('delay', delay, 's')
    if int(most_poles) != most_poles or most_poles < 1:
        raise ValueError(f'rational_response: most_poles must be an integer >= 1, got {most_poles!r}')
    x = np.linspace(0.0, 1.0, _CHECKS)                                          # f / highest
    values = np.asarray(response(x * highest), dtype=np.complex128) * np.exp(-2j * math.pi * delay * highest * x)
    if values.shape != x.shape or not np.all(np.isfinite(values)):
        raise ValueError(f'rational_response: the response must return one finite value per frequency, got shape '
                         f'{values.shape}')
    largest = float(np.max(np.abs(values)))
    if abs(values[0].imag) > 1e-9 * largest or not largest > 0.0:
        raise ValueError(f'rational_response: the response must be real at 0 Hz and not 0, got {values[0]!r}')
    step = (_CHECKS - 1) // (_SAMPLES - 1)
    band = 2.0 * math.pi * highest
    best = None
    for count in range(1, int(most_poles) + 1):
        poles, residues, constant = _fitted(1j * x[::step], values[::step], count, proper)
        lower = [k for k, pole in enumerate(poles) if pole.imag > 0.0]
        every = np.array(poles + [poles[k].conjugate() for k in lower])
        weights = np.array(residues + [residues[k].conjugate() for k in lower])
        fit = RationalResponse(every * band, weights * band, constant, delay=delay, highest=highest)
        inside, beyond = fit(x * highest), fit(_BEYOND * highest)
        if passive:
            lacking = max(-constant, -float(np.min(inside.real)), -float(np.min(beyond.real)), 0.0)
            constant, inside, beyond = constant + lacking, inside + lacking, beyond + lacking
        error = float(np.max(np.abs(inside - values))) / largest
        if not (math.isfinite(error) and np.max(np.abs(beyond)) <= _OVERSHOOT * largest):
            continue
        if best is None or error < best.error / largest:
            best = RationalResponse(fit.poles, fit.residues, constant, error * largest, highest, delay)
        if error <= tolerance:
            return best
    if best is None:
        raise ValueError(f'rational_response: every fit with up to {most_poles} poles grows beyond '
                         f'the band ({highest:.4g} Hz)')
    model_check.refuse(
        f'rational_response: {best.poles.size} poles follow the response up to {highest * 1e-9:.6g} GHz within '
        f'{best.error / largest:.3g} of its largest value only, more than the tolerance {tolerance:g} (most_poles '
        f'{most_poles}): allow more poles, a smaller band or a larger tolerance. If more poles hardly help, the '
        'response is not causal: a line table with a skin-effect resistance needs the internal inductance that '
        'belongs to it',
        'the written response differs from the given one by that much')
    return best
