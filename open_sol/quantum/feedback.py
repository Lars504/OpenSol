"""Measurement-based cooling of a mechanical mode (host numpy): cold damping through a derivative low-pass filter on a
homodyne current (closed loop by state augmentation), the conditional-state occupation (the best any filter of the
record achieves), and the rotating-wave closed forms used as references."""
# Cold damping: the force on P is -Gamma_fb x (velocity estimate), P = (dX/dt) / Omega_m. The current y = h X + noise
# (h = transduction at Omega_m: the response of y over that of X to a test force on P, real up to the readout phase)
# passes a low-pass z' = omega_f (y - z) whose derivative z' drives the force -k z', k = Gamma_fb (1 + e^2) /
# (Omega_m h), e = Omega_m / omega_f: K(W) = (1 + e^2) (-i W / Omega_m) omega_f / (omega_f - i W) per unit X, = -i + e
# at W = Omega_m, so the damping at Omega_m is Gamma_fb exactly and the spring shift Gamma_fb e / 2 (a readout phase
# phi of h turns the damping into Gamma_fb (cos phi - e sin phi)). State space with the filter state scaled to O(1)
# variance (s = z / sqrt(omega_f): the Lyapunov solve stays accurate): A_f = -omega_f, b_f = sqrt(omega_f), c_f = k
# omega_f sqrt(omega_f), d_f = -k omega_f (force -k z' = -k omega_f (y - z)), actuator = the mode's P unit vector. The
# realised damping is read from the closed-loop eigenvalue. Relative deviations from the rotating-wave closed form:
# ~Gamma omega_f / Omega_m^2 (broadband imprecision noise passed by the derivative), ~e^2 (filter), ~Gamma / Omega_m
# (counter-rotating terms).
# Rotating-wave closed forms (mechanical damping Gamma_m, bath n_th, backaction heating Gamma_ba [quanta/s] of an
# efficiency-eta quantum-limited position measurement: imprecision S_X = 1 / (8 eta Gamma_ba) two-sided, quadrature
# units): cold damping n = (Gamma_m n_th + Gamma_ba + Gamma_fb^2 / (16 eta Gamma_ba) - Gamma_fb / 2) / (Gamma_m +
# Gamma_fb), smallest at Gamma_fb = -Gamma_m + sqrt(Gamma_m^2 + (Gamma_m n_th + Gamma_ba + Gamma_m / 2) 16 eta
# Gamma_ba), -> (1 / sqrt(eta) - 1) / 2 for Gamma_m n_th << Gamma_ba. Conditional state (Riccati averaged over a
# period, V = v I): 4 eta Gamma_ba v^2 + Gamma_m v - (Gamma_m (n_th + 1/2) + Gamma_ba) = 0, n = v - 1/2 -> (1 /
# sqrt(eta) - 1) / 2 again.
import math
import warnings

import numpy as np

from .gaussian import GaussianSystem, efficiency_value, nonnegative, positive
from .measures import occupation

DEFAULT_FILTER_FACTOR = 30.0    # filter bandwidth / Omega_m when none is given
MAX_READOUT_PHASE = math.pi / 3.0   # |phase| of the transduction (folded to +-pi/2) above which cold damping warns
_BLIND_RTOL = 1e-12   # |h| / |h of the orthogonal quadrature| up to which a quadrature carries no motion (round-off)
_TRANSDUCTION_OFFSET = 1e-6   # h is read at Omega_m (1 + this): finite for an undamped open-loop mode (h is smooth)


def _model_of(system):
    return system.model() if isinstance(system, GaussianSystem) else system


def _mode_occupation(model, covariance, mode):
    quantum = covariance[:model.n_quantum, :model.n_quantum]
    return occupation(quantum, model.mode_names.index(mode))


def transduction(model, mode, measurement, oscillator_frequency):
    """Complex h(Omega_m) of a homodyne current (channel, angle, efficiency) per unit X of `mode`: the current's
    response over the X response to a test force on P, at Omega_m (1 + 1e-6) [rad/s] (off the pole of an undamped
    mode)."""
    model = _model_of(model)
    channel, angle, efficiency = measurement
    efficiency = efficiency_value(efficiency)
    output_rows, _ = model.outputs[channel] if channel in model.outputs else (None, None)
    if output_rows is None:
        raise ValueError(f'unknown output channel {channel!r}; channels: {list(model.outputs)}')
    u = np.array([math.cos(angle), math.sin(angle)])
    current = math.sqrt(2.0 * efficiency) * (u @ output_rows)
    x_slot, p_slot = model.mode_slots(mode)
    x_row = np.zeros(model.dimension)
    x_row[x_slot] = 1.0
    force = np.zeros(model.dimension)
    force[p_slot] = 1.0
    omega = positive('oscillator_frequency', oscillator_frequency)
    frequency = omega * (1.0 + _TRANSDUCTION_OFFSET) / (2.0 * math.pi)
    path = model.resolvent(frequency, np.vstack([current, x_row]), force)
    return complex(path[0, 0, 0] / path[0, 1, 0])


def cold_damping_filter(feedback_damping, oscillator_frequency, transduction_value, filter_bandwidth):
    """(filter_drift, filter_input, filter_output, filter_feedthrough) of the derivative low-pass cold-damping filter
    for LinearModel.with_feedback: damping feedback_damping [rad/s] at Omega_m [rad/s] for a real signed transduction
    [current per unit X], low-pass filter_bandwidth omega_f [rad/s]."""
    feedback_damping = nonnegative('feedback_damping', feedback_damping)
    omega = positive('oscillator_frequency', oscillator_frequency)
    bandwidth = positive('filter_bandwidth', filter_bandwidth)
    if not math.isfinite(transduction_value) or transduction_value == 0.0:
        raise ValueError(f'transduction must be finite and non-zero, got {transduction_value!r}')
    ratio = omega / bandwidth
    gain = feedback_damping * (1.0 + ratio * ratio) / (omega * transduction_value)
    root = math.sqrt(bandwidth)
    return np.array([[-bandwidth]]), np.array([root]), np.array([gain * bandwidth * root]), -gain * bandwidth


def cold_damping(model, mode, channel, feedback_damping, angle=0.0, efficiency=1.0, filter_bandwidth=None,
                 oscillator_frequency=None):
    """Closed-loop cold damping of `mode` from the homodyne current of `channel` (angle [rad], efficiency) with feedback
    damping Gamma_fb [rad/s]: {'model' (closed loop), 'covariance', 'occupation', 'damping' (closed-loop -2 Re of the
    mode eigenvalue) and 'frequency' (its Im) [rad/s], 'transduction' (complex h), 'filter_bandwidth' [rad/s],
    'warnings' (texts, also issued as RuntimeWarning)}.
    oscillator_frequency [rad/s] None = Im of the open-loop mode eigenvalue; filter_bandwidth None = 30 Omega_m.
    A current that carries the motion more than 60 degrees out of phase warns: the loop damps little and mostly shifts
    the frequency (or amplifies: UnstableSystemError once it outweighs the other damping). ValueError when the
    quadrature carries no motion at all."""
    model = _model_of(model)
    if oscillator_frequency is None:
        oscillator_frequency = model.mode_eigenvalue(mode).imag
    omega = positive('oscillator_frequency', oscillator_frequency)
    bandwidth = DEFAULT_FILTER_FACTOR * omega if filter_bandwidth is None else positive('filter_bandwidth',
                                                                                       filter_bandwidth)
    measurement = (channel, angle, efficiency_value(efficiency))
    h = transduction(model, mode, measurement, omega)
    signed = abs(h) if h.real >= 0.0 else -abs(h)
    phase = math.atan2(h.imag, h.real) if h.real >= 0.0 else math.atan2(-h.imag, -h.real)
    orthogonal = transduction(model, mode, (channel, angle + 0.5 * math.pi, measurement[2]), omega)
    if abs(h) <= _BLIND_RTOL * abs(orthogonal):   # both 0 included: the channel never sees the mode
        raise ValueError(f'the current of {channel!r} at angle {angle!r} rad does not carry the motion of {mode!r} '
                         f'(|h| = {abs(h)!r}): there is nothing to feed back; choose the quadrature that carries the '
                         'position')
    notes = []
    if abs(phase) > MAX_READOUT_PHASE:
        share = math.cos(phase) - omega / bandwidth * math.sin(phase)
        notes.append(f'the current of {channel!r} at angle {angle:.6g} rad carries the motion of {mode!r} '
                     f'{math.degrees(phase):.4g} deg out of phase (above {math.degrees(MAX_READOUT_PHASE):.3g}): only '
                     f'{share:.3g} of the feedback damping acts as damping{" (it amplifies)" if share < 0.0 else ""}, '
                     'the rest shifts the frequency; read the realised damping, not the requested one')
        warnings.warn(notes[0], RuntimeWarning, stacklevel=2)
    _, p_slot = model.mode_slots(mode)
    actuator = np.zeros(model.dimension)
    actuator[p_slot] = 1.0
    drift, gain_in, gain_out, through = cold_damping_filter(feedback_damping, omega, signed, bandwidth)
    closed = model.with_feedback(measurement, actuator, drift, gain_in, gain_out, through)
    covariance = closed.steady_covariance()
    eigenvalue = closed.mode_eigenvalue(mode)
    return {'model': closed, 'covariance': covariance, 'occupation': _mode_occupation(closed, covariance, mode),
            'damping': -2.0 * eigenvalue.real, 'frequency': eigenvalue.imag, 'transduction': h,
            'filter_bandwidth': bandwidth, 'warnings': tuple(notes)}


def conditional_state(model, mode, measurements):
    """{'covariance', 'occupation'} of `mode` conditioned on continuous homodyne records [(channel, angle,
    efficiency), ...]."""
    model = _model_of(model)
    model.mode_slots(mode)
    covariance = model.conditional_covariance(measurements)
    return {'covariance': covariance, 'occupation': _mode_occupation(model, covariance, mode)}


# ---- rotating-wave closed forms ----
def _feedback_rates(mechanical_damping, thermal_occupation, backaction_rate, efficiency):
    return (nonnegative('mechanical_damping', mechanical_damping), nonnegative('thermal_occupation',
                                                                               thermal_occupation),
            positive('backaction_rate', backaction_rate), efficiency_value(efficiency))


def cold_damping_occupation_rwa(mechanical_damping, thermal_occupation, backaction_rate, feedback_damping,
                                efficiency):
    """n = (Gamma_m n_th + Gamma_ba + Gamma_fb^2 / (16 eta Gamma_ba) - Gamma_fb / 2) / (Gamma_m + Gamma_fb): cold
    damping with an efficiency-eta quantum-limited position readout of backaction heating Gamma_ba [quanta/s]; rates
    [1/s]."""
    gamma_m, n_thermal, gamma_ba, efficiency = _feedback_rates(mechanical_damping, thermal_occupation,
                                                               backaction_rate, efficiency)
    gamma_fb = nonnegative('feedback_damping', feedback_damping)
    total = gamma_m + gamma_fb
    if total == 0.0:
        raise ValueError('mechanical_damping + feedback_damping is 0: no steady state')
    return (gamma_m * n_thermal + gamma_ba + gamma_fb ** 2 / (16.0 * efficiency * gamma_ba) - 0.5 * gamma_fb) / total


def optimal_feedback_damping_rwa(mechanical_damping, thermal_occupation, backaction_rate, efficiency):
    """Gamma_fb [1/s] minimising cold_damping_occupation_rwa (4 sqrt(eta) Gamma_ba at Gamma_m = 0)."""
    gamma_m, n_thermal, gamma_ba, efficiency = _feedback_rates(mechanical_damping, thermal_occupation,
                                                               backaction_rate, efficiency)
    heating = gamma_m * n_thermal + gamma_ba + 0.5 * gamma_m
    return -gamma_m + math.sqrt(gamma_m * gamma_m + 16.0 * efficiency * gamma_ba * heating)


def conditional_occupation_rwa(mechanical_damping, thermal_occupation, backaction_rate, efficiency):
    """n of the conditional state of a continuously position-measured oscillator (rotating-wave): v - 1/2 with 4 eta
    Gamma_ba v^2 + Gamma_m v = Gamma_m (n_th + 1/2) + Gamma_ba."""
    gamma_m, n_thermal, gamma_ba, efficiency = _feedback_rates(mechanical_damping, thermal_occupation,
                                                               backaction_rate, efficiency)
    a = 4.0 * efficiency * gamma_ba
    c = gamma_m * (n_thermal + 0.5) + gamma_ba
    return 2.0 * c / (gamma_m + math.sqrt(gamma_m * gamma_m + 4.0 * a * c)) - 0.5


def minimum_occupation(efficiency):
    """(1 / sqrt(eta) - 1) / 2: the measurement-limited occupation of feedback cooling and of the conditional state."""
    return 0.5 * (1.0 / math.sqrt(efficiency_value(efficiency)) - 1.0)
