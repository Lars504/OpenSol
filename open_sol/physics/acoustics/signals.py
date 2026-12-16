"""Time signals of the transient acoustics sources (pressure_acoustics_transient, ray_acoustics impulse responses):
Gaussian pulse, Ricker wavelet, continuous sine and Hann-windowed tone burst, with their exact first and second time
derivatives (host numpy; vectorised over times)."""
import math
from dataclasses import dataclass

import numpy as np

SIGNAL_KINDS = ('gaussian_pulse', 'ricker', 'sine', 'tone_burst')


@dataclass(frozen=True)
class Signal:
    """s(t) = amplitude x shape(t): 'gaussian_pulse' exp(-((t - delay) / width)^2); 'ricker' (1 - 2 u^2) exp(-u^2), u =
    pi frequency (t - delay); 'sine' sin(2 pi frequency t) for t >= 0; 'tone_burst' sin(2 pi f t) sin^2(pi t / T) for 0
    <= t <= T = cycles / f, else 0. Times [s], frequency [Hz]; 0 before t = 0 for 'sine' / 'tone_burst' (the sine's
    derivative jumps there)."""
    kind: str
    amplitude: float = 1.0
    frequency: float = 1000.0
    delay: float = 0.0
    width: float = 1e-4
    cycles: float = 4.0

    def __post_init__(self):
        if self.kind not in SIGNAL_KINDS:
            raise ValueError(f"signal kind must be one of {', '.join(SIGNAL_KINDS)}, got {self.kind!r}")
        if self.kind == 'gaussian_pulse' and not self.width > 0.0:
            raise ValueError(f'a gaussian_pulse needs width > 0 s, got {self.width!r}')
        if self.kind != 'gaussian_pulse' and not self.frequency > 0.0:
            raise ValueError(f'a {self.kind} needs frequency > 0 Hz, got {self.frequency!r}')
        if self.kind == 'tone_burst' and not self.cycles > 0.0:
            raise ValueError(f'a tone_burst needs cycles > 0, got {self.cycles!r}')

    def value(self, t):
        """s(t) at times t [s] (number or array)."""
        return self.evaluate(t)[0]

    def derivative(self, t):
        """ds/dt at times t [s]."""
        return self.evaluate(t)[1]

    def second_derivative(self, t):
        """d^2 s / dt^2 at times t [s]."""
        return self.evaluate(t)[2]

    def evaluate(self, t) -> tuple:
        """(s, ds/dt, d^2 s/dt^2) at times t [s] (float64 arrays of t's shape)."""
        t = np.asarray(t, dtype=np.float64)
        a = self.amplitude
        if self.kind == 'gaussian_pulse':
            u = (t - self.delay) / self.width
            value = a * np.exp(-u * u)
            return value, -2.0 * u / self.width * value, (4.0 * u * u - 2.0) / self.width ** 2 * value
        if self.kind == 'ricker':
            rate = math.pi * self.frequency
            u = rate * (t - self.delay)
            u2 = u * u
            envelope = a * np.exp(-u2)
            return ((1.0 - 2.0 * u2) * envelope, rate * envelope * u * (4.0 * u2 - 6.0),
                    rate * rate * envelope * (-8.0 * u2 * u2 + 24.0 * u2 - 6.0))
        omega = 2.0 * math.pi * self.frequency
        on = t >= 0.0
        sine, cosine = np.sin(omega * t), np.cos(omega * t)
        if self.kind == 'sine':
            return (np.where(on, a * sine, 0.0), np.where(on, a * omega * cosine, 0.0),
                    np.where(on, -a * omega * omega * sine, 0.0))
        duration = self.cycles / self.frequency
        on = on & (t <= duration)
        rate = math.pi / duration
        window = np.sin(rate * t) ** 2
        window_rate = rate * np.sin(2.0 * rate * t)
        window_curvature = 2.0 * rate * rate * np.cos(2.0 * rate * t)
        return (np.where(on, a * sine * window, 0.0),
                np.where(on, a * (omega * cosine * window + sine * window_rate), 0.0),
                np.where(on, a * (-omega * omega * sine * window + 2.0 * omega * cosine * window_rate
                                  + sine * window_curvature), 0.0))

    def text(self) -> str:
        if self.kind == 'gaussian_pulse':
            return f'gaussian pulse {self.amplitude:.4g}, width {self.width:.4g} s, delay {self.delay:.4g} s'
        if self.kind == 'ricker':
            return f'ricker {self.amplitude:.4g}, {self.frequency:.4g} Hz, delay {self.delay:.4g} s'
        if self.kind == 'sine':
            return f'sine {self.amplitude:.4g}, {self.frequency:.4g} Hz'
        return f'tone burst {self.amplitude:.4g}, {self.frequency:.4g} Hz, {self.cycles:g} cycles'
