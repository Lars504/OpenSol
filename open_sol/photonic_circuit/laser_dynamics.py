"""A laser that light coming back acts on (component 'laser' with returning_light 'acts'): its rate equations at one
bias in numbers a data sheet or a modulation measurement gives, and its stationary states behind a steady reflection.

Equations. A is the emitted field, |A|^2 = P the power that leaves the laser [W], r the wave that comes back to it
[sqrt(W)], both around the free-running frequency in exp(+j omega t); n [1/s] is the gain rate of the carriers above its
free-running value:
    dA/dt = (G - 1 / tau_p) A / 2 + j alpha n A / 2 + kappa r + noise,    G = ((1 + eps P0) / tau_p + n) / (1 + eps P)
    dn/dt = -n / tau_n - c (G P - P0 / tau_p)
These are the rate equations of open_sol.laser.lumped (the uncompressed gain drives the phase, more carriers raise the
frequency), with a gain linear in the carriers around the bias and the pump eliminated by the free-running state n = 0,
P = P0; they need no geometry of the laser. For r = rho A(t - tau) they are the Lang-Kobayashi equations. What light the
circuit returns, over how many paths and how much later, is not in them: r is the wave the circuit itself sends.

kappa = output_share / tau_p is the rate at which light leaves through the output. For a laser with facets of power
reflectivity R and round-trip time t_L it is -ln(R) / t_L, equal to the usual (1 - R) / (sqrt(R) t_L) within 7 % for
R = 0.3 (both take the field averaged along the laser). With light entering as +kappa r the output face reflects r
directly with the factor -sqrt(reflectance) (parts.light_source): at reflectance 1 the light that leaves, |A - r|^2,
comes back, |r|^2, and is stored balances exactly. Below it 2 (1 - sqrt(reflectance)) Re(conj(A) r) is missing, what
injected light gains on its first pass, which an averaged field does not know.

The given numbers, with w_r = 2 pi relaxation_frequency, X = c P0 / (1 + eps P0), b = eps P0 / (1 + eps P0):
    w_r^2 = (X + b / tau_n) / tau_p,    damping rate = 1 / tau_n + X + b / tau_p = 1 / tau_n + K relaxation_frequency^2
so the damping factor K [s] gives the gain compression; 4 pi^2 tau_p is its smallest value, that without compression.
open_sol.laser gives them for a computed laser: LumpedLaser.small_signal(current).relaxation_frequency and .damping,
diode.photon_lifetime, 1 / diode.recombination.slope(density).
Noise: spontaneous emission adds random fields with <|dA|^2> = s dt, the carriers pay for the photons. The linewidth of
the free-running laser gives s; its intensity noise and relaxation peak follow. Shot noise of pump and recombination is
not in it.

Behind a steady reflection r = rho(omega) A a state of constant power and frequency has
    G = 1 / tau_p - 2 kappa Re rho,    omega - omega_0 = alpha n / 2 + kappa Im rho,
without compression omega - omega_0 = -kappa |rho| sqrt(1 + alpha^2) sin(theta + atan(alpha)), rho = |rho| exp(-j
theta).
C = kappa sqrt(1 + alpha^2) |d rho / d omega|, for one echo kappa |rho| tau sqrt(1 + alpha^2): for one echo with C < 1
there is one state whatever the phase, beyond it there can be several.
Onset of instability, both for kappa |rho| small against w_r:
  - safe: below damping / (2 sqrt(1 + alpha^2)) feedback of any phase and delay leaves the relaxation oscillation damped
    (first order in kappa |rho| of the characteristic equation);
  - critical: damping sqrt(1 + alpha^2) / (2 alpha^2), the known estimate for the onset of coherence collapse of the
    state with the narrowest line behind a long path (relaxation_frequency tau > 1, alpha well above 1; Helms and
    Petermann, IEEE J. Quantum Electron. 26, 833 (1990)).
Not modelled: other modes and polarisations of the laser, its heating, spatial hole burning, a pump that changes."""
import math
from dataclasses import dataclass

import numpy as np

_NUDGE = 2e3                             # Hz to each side for the slope of the phase: delays to 10 us within 1 %
_WIDER = 1.3                             # searched range over the largest shift without compression
_RESOLVED = 0.3                          # largest step of the reflection between two frequencies of the search
_MOST_POINTS = 20_001                    # of the search; more states than that resolves are not listed
_REFINEMENTS = 60


@dataclass(frozen=True)
class LaserDynamics:
    """Module header. power: free running [W]; relaxation_frequency [Hz] and damping_factor K [s] hold at it;
    damping_factor None: no gain compression. linewidth: free running, 0: no noise."""
    power: float
    photon_lifetime: float
    carrier_lifetime: float              # of a small change of the carriers at the bias [s]
    relaxation_frequency: float
    damping_factor: float
    linewidth_enhancement: float         # alpha
    output_share: float                  # of the light lost in the laser that leaves through this output
    linewidth: float = 0.0

    def __post_init__(self):
        if not self.photon_lifetime < 0.1 * self.carrier_lifetime:
            raise ValueError(f'the photon lifetime {self.photon_lifetime:.4g} s must be well below the carrier '
                             f'lifetime {self.carrier_lifetime:.4g} s (a tenth of it at most)')
        least = 4.0 * math.pi ** 2 * self.photon_lifetime
        if self.damping_factor is not None and self.damping_factor < least * (1.0 - 1e-9):
            raise ValueError(f'the damping factor {self.damping_factor:.4g} s lies below 4 pi^2 x the photon lifetime '
                             f'= {least:.4g} s, the damping without gain compression: raise it, lower the photon '
                             'lifetime, or leave it empty')
        if not (self.compressed < 0.5 and self.stimulated > 0.0):
            raise ValueError('photon lifetime, carrier lifetime, relaxation frequency and damping factor do not belong '
                             'to one laser: so much damping needs a gain compression that stops the oscillation')

    # ---- rates ----
    @property
    def loss(self) -> float:
        """1 / tau_p [1/s]."""
        return 1.0 / self.photon_lifetime

    @property
    def coupling(self) -> float:
        """kappa [1/s]."""
        return self.output_share * self.loss

    @property
    def compressed(self) -> float:
        """b = eps P0 / (1 + eps P0)."""
        if self.damping_factor is None:
            return 0.0
        excess = self.damping_factor - 4.0 * math.pi ** 2 * self.photon_lifetime
        return max(excess, 0.0) * self.relaxation_frequency ** 2 / (self.loss - 1.0 / self.carrier_lifetime)

    @property
    def stimulated(self) -> float:
        """X [1/s]."""
        return ((2.0 * math.pi * self.relaxation_frequency) ** 2 * self.photon_lifetime
                - self.compressed / self.carrier_lifetime)

    @property
    def compression(self) -> float:
        """eps [1/W]."""
        return self.compressed / ((1.0 - self.compressed) * self.power)

    @property
    def load(self) -> float:
        """c [1/(s W)]."""
        return self.stimulated / ((1.0 - self.compressed) * self.power)

    @property
    def damping(self) -> float:
        """Rate [1/s] of the relaxation oscillation: its amplitude falls as exp(-damping t / 2)."""
        return 1.0 / self.carrier_lifetime + self.stimulated + self.compressed * self.loss

    @property
    def emission(self) -> float:
        """s [W/s]: <|dA|^2> / dt of the random fields that make the linewidth. Power kicks reach the phase through the
        carriers by n = -(power kick) X / ((1 - b) P0 tau_p w_r^2) at low frequency."""
        through = self.stimulated / (1.0 - self.compressed) * self.loss / (
            2.0 * math.pi * self.relaxation_frequency) ** 2
        return 4.0 * math.pi * self.power * self.linewidth / (1.0 + (self.linewidth_enhancement * through) ** 2)

    @property
    def enhancement(self) -> float:
        """sqrt(1 + alpha^2)."""
        return math.hypot(1.0, self.linewidth_enhancement)

    # ---- behind a steady reflection ----
    def steady(self, reflection) -> tuple:
        """(power [W], angular frequency shift [rad/s]) that reflection(s) rho ask for; power nan where the light
        injected exceeds the loss of the laser."""
        reflection = np.asarray(reflection, dtype=np.complex128)
        gain = self.loss - 2.0 * self.coupling * reflection.real
        recovery, free = 1.0 / self.carrier_lifetime, self.loss * (1.0 + self.compression * self.power)
        with np.errstate(divide='ignore', invalid='ignore'):
            power = (self.load * self.loss * self.power + recovery * (free - gain)) / (
                gain * (self.load + recovery * self.compression))
        power = np.where(gain > 0.0, power, math.nan)
        carriers = gain * (1.0 + self.compression * power) - free
        return power, 0.5 * self.linewidth_enhancement * carriers + self.coupling * reflection.imag

    def _level(self, rate) -> float:
        return 20.0 * math.log10(rate / self.coupling)

    @property
    def safe_level(self) -> float:
        """Returned over emitted power [dB] up to which no phase or delay undamps the laser (module header)."""
        return self._level(0.5 * self.damping / self.enhancement)

    @property
    def critical_level(self) -> float:
        """Estimated onset of coherence collapse [dB] (module header); None for |alpha| <= 1, where it does not hold."""
        alpha = abs(self.linewidth_enhancement)
        return self._level(0.5 * self.damping * self.enhancement / alpha ** 2) if alpha > 1.0 else None


@dataclass(frozen=True)
class StationaryState:
    """A state of constant power [W], frequency_shift [Hz] from the free-running laser. restoring: a small shift is
    pulled back; the states in between never last. Even a restoring one can be undamped (module header)."""
    frequency_shift: float
    power: float
    restoring: bool


@dataclass(frozen=True, eq=False)
class FeedbackEstimate:
    """The laser behind the circuit with all modulators at their bias. reflection: complex, returned over emitted wave
    at the free-running frequency; delay [s]: slope of its phase, None without light; strength: C; states: every
    StationaryState by rising frequency, None where there are too many to list; levels [dB]: LaserDynamics."""
    reflection: complex
    delay: float
    strength: float
    states: tuple
    safe_level: float
    critical_level: float

    @property
    def level(self) -> float:
        """Returned over emitted power [dB]; -inf without any."""
        size = abs(self.reflection)
        return 20.0 * math.log10(size) if size > 0.0 else -math.inf

    @property
    def phase(self) -> float:
        """Phase delay [rad] of the light on its way out and back, 0 .. 2 pi."""
        return float(-np.angle(self.reflection) % (2.0 * math.pi))

    def to_dict(self) -> dict:
        """{'level' [dB] or None, 'phase' [rad], 'delay' [s] or None, 'strength', 'safe_level', 'critical_level' [dB] or
        None, 'states': None or [{'frequency_shift' [Hz], 'power' [W], 'restoring'}]}."""
        return {'level': self.level if abs(self.reflection) > 0.0 else None, 'phase': self.phase, 'delay': self.delay,
                'strength': self.strength, 'safe_level': self.safe_level, 'critical_level': self.critical_level,
                'states': None if self.states is None else [
                    {'frequency_shift': state.frequency_shift, 'power': state.power, 'restoring': state.restoring}
                    for state in self.states]}


def feedback_estimate(dynamics, frequency, reflection) -> FeedbackEstimate:
    """Of a laser that runs freely at `frequency` [Hz]. reflection(ascending frequencies (f,)) -> rho (f,)."""
    near = frequency + _NUDGE * np.array([-1.0, 0.0, 1.0])
    rho = np.asarray(reflection(near))
    slope = complex((rho[2] - rho[0]) / (2.0 * math.pi * (near[2] - near[0])))
    value = complex(rho[1])
    delay = None if value == 0.0 else -(slope * value.conjugate()).imag / abs(value) ** 2
    return FeedbackEstimate(value, delay, dynamics.coupling * dynamics.enhancement * abs(slope),
                            _states(dynamics, frequency, reflection, abs(value)), dynamics.safe_level,
                            dynamics.critical_level)


def _states(dynamics, frequency, reflection, largest):
    """All zeros of (frequency shift - the shift its reflection asks for), None if they are too dense to find."""
    scale, points = _WIDER * dynamics.coupling * dynamics.enhancement / (2.0 * math.pi), 65
    largest = max(largest, 1e-6)                           # dark at this frequency is perhaps not dark beside it
    while True:
        offsets = np.linspace(-scale * largest, scale * largest, points)
        rho = np.asarray(reflection(frequency + offsets))
        found = float(np.max(np.abs(rho)))
        if found == 0.0:
            return (StationaryState(0.0, dynamics.power, True),)
        if found > 1.1 * largest:                          # the range must hold the shift of the largest reflection
            largest = found
        elif np.max(np.abs(np.diff(rho))) > _RESOLVED * found:
            points = 2 * points - 1
            if points > _MOST_POINTS:
                return None
        else:
            break

    def mismatch(offsets, rho):
        return 2.0 * math.pi * offsets - dynamics.steady(rho)[1]
    value = mismatch(offsets, rho)
    rising = (value[:-1] <= 0.0) & (value[1:] > 0.0)
    crossed = np.flatnonzero(rising | ((value[:-1] > 0.0) & (value[1:] <= 0.0)))
    low, high, below, above = offsets[crossed], offsets[crossed + 1], value[crossed], value[crossed + 1]
    if crossed.size == 0:                                  # so much light returns that the laser needs no gain
        return ()
    side, middle, power = np.zeros(crossed.size), low, low
    enough = max(1e-8 * 2.0 * math.pi * scale * largest, 8.0 * math.pi * float(np.spacing(frequency)))
    for _ in range(_REFINEMENTS):                          # regula falsi, Illinois rule
        middle = low - below * (high - low) / (above - below)
        ordered, place = np.unique(frequency + middle, return_inverse=True)               # neighbours may meet
        rho = np.asarray(reflection(ordered))[place]
        power, value = dynamics.steady(rho)[0], mismatch(middle, rho)
        if not np.any(np.abs(value) > enough):
            break
        same = np.sign(value) == np.sign(below)            # the zero lies above middle
        above = np.where(same, np.where(side > 0.0, 0.5 * above, above), value)
        below = np.where(same, value, np.where(side < 0.0, 0.5 * below, below))
        low, high, side = np.where(same, middle, low), np.where(same, high, middle), np.where(same, 1.0, -1.0)
    return tuple(StationaryState(float(shift), float(watts), bool(up))
                 for shift, watts, up in zip(middle, power, rising[crossed]) if math.isfinite(watts))
