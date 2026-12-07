"""Quantum limits of estimating a parameter from a coherent output field (host numpy): quantum Fisher information
(Cramer-Rao bound), the Fisher information a homodyne or intensity (split-detector) measurement extracts, their ratio as
a detection efficiency, and the gain of a squeezed input with imperfect mode overlap and loss."""
# The output is a multimode coherent state with amplitudes alpha_m(theta) [sqrt(photons / s)] in an orthonormal mode
# basis (pixels, plane waves, any), d_m = d alpha_m / d theta its derivative [sqrt(photons / s) per unit theta]. All
# Fisher informations are rates I [1 / (theta^2 s)]: T seconds of data bound var(theta) >= 1 / (I T); the equivalent
# one-sided white imprecision is S_theta = 2 / I [theta^2 / Hz].
# Quantum Fisher rate of a displaced (coherent) state: I_Q = 4 sum_m |d_m|^2.
# Homodyne of the mode u (normalised, b_u = u^dag a) at local-oscillator phase phi, efficiency eta: the quadrature
# (b_u e^-i phi + h.c.) / sqrt(2) moves by sqrt(2) Re(e^-i phi u^dag d) per unit theta over vacuum noise 1/2 (signal x
# sqrt(eta), noise unchanged): I = 4 eta [Re(e^-i phi u^dag d)]^2, at the best phase 4 eta |u^dag d|^2.
# Intensity detection with pixel weights w (split detector: w = +-1 on two halves): D = sum w_m n_m, d<D>/d theta = 2
# sum w_m Re(alpha_m^* d_m), shot noise sum w_m^2 |alpha_m|^2: I = 4 eta (sum w Re(alpha^* d))^2 / sum w^2 |alpha|^2 (a
# homodyne with the field itself as local oscillator in the mode u ~ w alpha).
# Efficiency of a detection = I / I_Q (1 for homodyne in the mode u ~ d at its phase).
# Squeezed input in mode s with overlap o = u^dag s with the detected mode, squeezing factor exp(-2 r) (SNU), angle
# error psi between the squeezed and the detected quadrature, detection efficiency eta: the detected noise is eta [|o|^2
# (exp(-2 r) cos^2 psi + exp(2 r') sin^2 psi) + 1 - |o|^2] + 1 - eta [SNU] (r' the antisqueezing), and I scales by
# 1 / noise (the signal is unchanged).
import math

import numpy as np

from .gaussian import efficiency_value, nonnegative, positive
from .measures import from_db


def _vector(name, value):
    vector = np.asarray(value, dtype=np.complex128).reshape(-1)
    if vector.size == 0 or not np.all(np.isfinite(vector)):
        raise ValueError(f'{name} must be a non-empty finite vector')
    return vector


def quantum_fisher_rate(derivative):
    """I_Q = 4 ||d alpha / d theta||^2 [1 / (theta^2 s)] of a coherent output (the quantum Cramer-Rao bound var >= 1 /
    (I_Q T))."""
    return 4.0 * float(np.sum(np.abs(_vector('derivative', derivative)) ** 2))


def homodyne_fisher_rate(derivative, lo_mode, lo_phase=None, efficiency=1.0):
    """Fisher rate of a homodyne in the local-oscillator mode lo_mode (normalised here) at lo_phase [rad] (None = the
    best phase), efficiency eta: 4 eta [Re(e^-i phi u^dag d)]^2."""
    derivative = _vector('derivative', derivative)
    mode = _vector('lo_mode', lo_mode)
    if mode.size != derivative.size:
        raise ValueError(f'lo_mode has {mode.size} entries for {derivative.size} derivative entries')
    norm = float(np.linalg.norm(mode))
    if norm == 0.0:
        raise ValueError('lo_mode is zero')
    projection = complex(np.vdot(mode, derivative)) / norm
    eta = efficiency_value(efficiency)
    if lo_phase is None:
        return 4.0 * eta * abs(projection) ** 2
    return 4.0 * eta * (projection * complex(math.cos(lo_phase), -math.sin(lo_phase))).real ** 2


def intensity_fisher_rate(field, derivative, weights, efficiency=1.0):
    """Fisher rate of intensity detection with pixel weights (split detector: +-1) of a coherent field alpha [sqrt(
    photons / s)] per pixel mode: 4 eta (sum w Re(alpha^* d))^2 / sum w^2 |alpha|^2."""
    field = _vector('field', field)
    derivative = _vector('derivative', derivative)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    if not field.size == derivative.size == weights.size or not np.all(np.isfinite(weights)):
        raise ValueError(f'field ({field.size}), derivative ({derivative.size}) and finite weights ({weights.size}) '
                         'must have the same length')
    noise = float(np.sum(weights ** 2 * np.abs(field) ** 2))
    if noise == 0.0:
        raise ValueError('the weighted field is zero: no shot noise, no signal (intensity detection needs a carrier)')
    signal = float(np.sum(weights * (np.conj(field) * derivative).real))
    return 4.0 * efficiency_value(efficiency) * signal * signal / noise


def detection_efficiency(derivative, fisher_rate):
    """fisher_rate / quantum_fisher_rate(derivative): the fraction of the information a detection extracts."""
    return nonnegative('fisher_rate', fisher_rate) / positive('quantum Fisher rate', quantum_fisher_rate(derivative))


def imprecision(fisher_rate):
    """One-sided white imprecision 2 / I [theta^2 / Hz] of a Fisher rate I."""
    return 2.0 / positive('fisher_rate', fisher_rate)


def squeezed_noise(squeezing_db, overlap=1.0, efficiency=1.0, angle_error=0.0, antisqueezing_db=None):
    """Detected noise [SNU] of a homodyne whose mode overlaps a squeezed input (squeezing_db >= 0 below shot noise,
    antisqueezing_db None = pure) by the complex or real overlap o (|o| <= 1), angle_error [rad] between the squeezed
    and detected quadratures, detection efficiency eta."""
    squeezing_db = nonnegative('squeezing_db', squeezing_db)
    antisqueezing_db = squeezing_db if antisqueezing_db is None else nonnegative('antisqueezing_db', antisqueezing_db)
    if antisqueezing_db < squeezing_db * (1.0 - 1e-12):
        raise ValueError('antisqueezing_db below squeezing_db violates the uncertainty relation')
    weight = abs(complex(overlap)) ** 2
    if weight > 1.0 + 1e-12:
        raise ValueError(f'|overlap| must be <= 1, got {abs(complex(overlap))!r}')
    weight = min(weight, 1.0)
    eta = efficiency_value(efficiency)
    squeezed = (from_db(-squeezing_db) * math.cos(angle_error) ** 2
                + from_db(antisqueezing_db) * math.sin(angle_error) ** 2)
    return eta * (weight * squeezed + 1.0 - weight) + 1.0 - eta


def squeezed_fisher_rate(fisher_rate, squeezing_db, overlap=1.0, efficiency=1.0, angle_error=0.0,
                         antisqueezing_db=None):
    """Fisher rate of a homodyne measurement (fisher_rate: its rate with a vacuum input, the same efficiency) improved
    by a squeezed input: fisher_rate / squeezed_noise(...) with the detection loss counted in the noise only."""
    noise = squeezed_noise(squeezing_db, overlap, efficiency, angle_error, antisqueezing_db)
    return nonnegative('fisher_rate', fisher_rate) / noise
