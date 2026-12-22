"""Results shared by the laser models: the optical waveform handed to other time-domain models and the light-current
curve (host numpy, plain arrays).

Convention exp(+j omega t), as in open_sol.circuit: the guided field is Re{A(t) exp(j 2 pi reference_frequency t)}
with |A|^2 = power [W], so light above the reference frequency turns A forwards. `envelope`, `time_step` and
`reference_frequency` are all a downstream model needs."""
import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class OpticalWaveform:
    """Complex envelope [sqrt(W)] at start_time + k time_step [s] around reference_frequency [Hz]."""
    envelope: np.ndarray
    time_step: float
    reference_frequency: float
    start_time: float = 0.0

    @property
    def times(self):
        return self.start_time + self.time_step * np.arange(self.envelope.size)

    @property
    def power(self):
        """|A|^2 [W]."""
        return self.envelope.real ** 2 + self.envelope.imag ** 2

    @property
    def frequency_shift(self):
        """Instantaneous frequency minus reference_frequency [Hz] (the chirp): central differences of the phase. A shift
        beyond 1 / (2 time_step) aliases; where the power vanishes it is noise."""
        return np.gradient(np.unwrap(np.angle(self.envelope)), self.time_step) / (2.0 * math.pi)


@dataclass(frozen=True, eq=False)
class LightCurrent:
    """Light-current curve; arrays (n_currents,)."""
    currents: np.ndarray             # [A]
    left_power: np.ndarray           # out of the facet at z = 0 [W]
    right_power: np.ndarray          # out of the facet at z = length [W]
    density: np.ndarray              # carrier density [1/m^3] (travelling wave: mean over the length)
    photon_density: np.ndarray = None    # lumped model [1/m^3]
    frequency_shift: np.ndarray = None   # lumped model: from the cold reference [Hz]
    drift: np.ndarray = None             # travelling wave: change of the power between the halves of the average

    @property
    def total_power(self):
        return self.left_power + self.right_power
