"""ERK4(3) steps in the interaction picture for spectra that obey dy/dz = L y + N(y) with a diagonal linear part L (host
numpy): the step, its two error estimates and the step-size rule shared by the Lugiato-Lefever and the pulse solvers,
and the adaptive march of the pulse solvers."""
# Step (Balac & Mahe 2013): with half = exp(h L / 2) the linear part is exact, N takes the classic Runge-Kutta stages
#   k1 = half N(y),  k2 = N(half y + h k1 / 2),  k3 = N(half y + h k2 / 2),  k4 = N(half (half y + h k3)),
#   y4 = half (half y + h (k1 + 2 k2 + 2 k3) / 6) + h k4 / 6,   k5 = N(y4) (the first stage of the next step),
#   y3 = the same with h (2 k4 + 3 k5) / 30 in place of h k4 / 6;   error estimate 1: y4 - y3 = h (k4 - k5) / 10.
# Estimate 1 measures how consistent the stages are and vanishes where N does not depend on what it drives (a weak
# harmonic of an undepleted pump, a weak wave shed by a pulse), although N then turns against the linear phase and the
# step is a Simpson quadrature of that turn. Estimate 2 measures the turn, line by line: with the three samples of N
# carried to the end of the step, bend = half (k1 - k2 - k3) + k4 is the second difference (q h / 2)^2 N of a drive that
# turns at the rate q against its line; Simpson's error h N (q h)^4 / 2880 = h |bend|^2 / (180 |N|), taken 5 x larger
# because the formula falls short once q h > 1. march uses both; the comb solver only the first, with a capped step.
import math

import numpy as np

SAFETY = 0.9                 # step controller
GROWTH_LIMIT = 2.0
SHRINK_LIMIT = 0.2
LANDING = 1e-6               # a remaining interval within (1 + this) of the step is taken whole
_UNDERFLOW = 1e-14           # step / length below which a march gives up
_TINY = 1e-300


def rms(values, axis=-1):
    """Root mean square of |values| along an axis (or axes)."""
    return np.sqrt(np.mean(values.real * values.real + values.imag * values.imag, axis=axis))


def step(nonlinear, spectrum, current, half, h, embedded=True):
    """One step h: (fourth-order solution, third-order one or None, N at the new solution, stages (k1, k2, k3, k4));
    current = N(spectrum), half = exp(h L / 2) (broadcast)."""
    inner = half * spectrum
    k1 = half * current
    k2 = nonlinear(inner + (0.5 * h) * k1)
    k3 = nonlinear(inner + (0.5 * h) * k2)
    k4 = nonlinear(half * (inner + h * k3))
    beta = half * (inner + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3))
    fourth = beta + (h / 6.0) * k4
    k5 = nonlinear(fourth)
    third = beta + (h / 30.0) * (2.0 * k4 + 3.0 * k5) if embedded else None
    return fourth, third, k5, (k1, k2, k3, k4)


def relative_error(difference, solution, axis=-1) -> float:
    """Error estimate: rms of the difference over the rms of the solution, the worst of a batch."""
    return float(np.max(rms(difference, axis) / np.maximum(rms(solution, axis), _TINY)))


def turning_error(stages, half, h):
    """Estimate 2 of the header, per line."""
    k1, k2, k3, k4 = stages
    middle = k2 + k3
    bend = half * (k1 - middle) + k4
    drive = np.sqrt((k1.real ** 2 + k1.imag ** 2 + 0.25 * (middle.real ** 2 + middle.imag ** 2)
                     + k4.real ** 2 + k4.imag ** 2) / 3.0)
    return (h / 36.0) * (bend.real ** 2 + bend.imag ** 2) / np.maximum(drive, _TINY)


def step_factor(error, tolerance) -> float:
    """Factor of the next step size from an error estimate (non-finite: the strongest cut)."""
    if not math.isfinite(error):
        return SHRINK_LIMIT
    if error == 0.0:
        return GROWTH_LIMIT
    return min(GROWTH_LIMIT, max(SHRINK_LIMIT, SAFETY * (tolerance / error) ** 0.25))


def march(nonlinear, linear, spectrum, stops, tolerance, max_step, first_step=None, breaks=(), axis=-1, name='march'):
    """Generator over the accepted steps from 0 to stops[-1]: (position, solution, step, rejected steps so far). Every
    stop (ascending, > 0) is hit exactly; at a stop in `breaks` N is evaluated again before the march goes on (the
    caller changes the equation there). tolerance None: fixed steps of max_step. axis: the lines of one run."""
    size = max_step if tolerance is None or first_step is None else min(first_step, max_step)
    current = nonlinear(spectrum)
    position, rejected = 0.0, 0
    length = stops[-1]
    cached, half = None, None
    for target in stops:
        while position < target:
            remaining = target - position
            landing = remaining <= size * (1.0 + LANDING)
            h = remaining if landing else size
            if size < _UNDERFLOW * length:
                raise RuntimeError(f'{name}: step {h:.3g} m underflow at z = {position:.6g} m (tolerance too tight, or '
                                   'the field diverges)')
            if h != cached:
                cached, half = h, np.exp(0.5 * h * linear)
            fourth, third, following, stages = step(nonlinear, spectrum, current, half, h, tolerance is not None)
            if tolerance is not None:
                error = max(relative_error(fourth - third, fourth, axis),
                            relative_error(turning_error(stages, half, h), fourth, axis))
                if not error <= tolerance:                                    # NaN too
                    rejected += 1
                    size = h * step_factor(error, tolerance)
                    continue
                grown = h * step_factor(error, tolerance)
                size = min(max_step, max(size, grown) if landing else grown)
            spectrum, current = fourth, following
            position = target if landing else position + h
            yield position, spectrum, h, rejected
            if landing and target in breaks:
                current = nonlinear(spectrum)
