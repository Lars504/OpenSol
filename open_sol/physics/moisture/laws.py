"""Material and climate laws of moisture_transport: the saturation pressure of water, Arrhenius diffusivity and Henry
solubility, the material vocabulary (MOISTURE_SCHEMA) and the table of storage / reflow steps (ClimateSteps).

Saturation pressure over liquid water: W. Wagner, A. Pruss, J. Phys. Chem. Ref. Data 22, 783 (1993), eq. (1), the vapour
pressure equation of the IAPWS release SR1-86(1992) on the saturation properties of ordinary water substance, on ITS-90,
from the triple point to the critical point. It gives 611.657 Pa at 273.16 K and 101.325 kPa at 373.124 K.

Diffusivity and solubility: D = D_0 exp(-E_D / (R T)), S = S_0 exp(+E_S / (R T)) with energies in J/mol, Henry's law C =
S p; both follow an Arrhenius law in packaging polymers (review: B. Han, D.-S. Kim, J. Electron. Packag. 139 (2017),
doi 10.1115/1.4035598). A concentration normalised by a constant saturation value is no valid unknown while the
solubility changes with temperature (X. J. Fan, G. Q. Zhang, W. D. van Driel, L. J. Ernst, IEEE Trans. Compon. Packag.
Technol. 31(2) (2008)), so the solver works with p. Host numpy only."""
import math

import numpy as np

from ...core.constants import GAS_CONSTANT

CRITICAL_TEMPERATURE = 647.096      # K
CRITICAL_PRESSURE = 22.064e6        # Pa
TRIPLE_TEMPERATURE = 273.16         # K, lower end of the liquid-vapour line
_SATURATION_TERMS = ((-7.85951783, 1.0), (1.84408259, 1.5), (-11.7866497, 3.0), (22.6807411, 3.5), (-15.9618719, 4.0),
                     (1.80122502, 7.5))   # (coefficient, exponent of 1 - T / T_c)

# MaterialGrid arrays; diffusivity or solubility 0 = the material takes up no water (it is left out of the solve)
MOISTURE_SCHEMA = {'moisture_diffusivity': 0.0, 'moisture_diffusion_energy': 0.0, 'moisture_solubility': 0.0,
                   'moisture_solution_energy': 0.0, 'moisture_swelling': 0.0}

HOLD, RAMP = 'hold', 'ramp'
TRANSITIONS = (HOLD, RAMP)


def temperature_problem(temperature) -> str:
    """'' for temperatures [K] (number or array) on the liquid-vapour line, else what is wrong."""
    values = np.asarray(temperature, dtype=np.float64)
    if not values.size:
        return ''
    if not np.isfinite(values).all():
        return 'the temperature is not finite'
    low, high = float(values.min()), float(values.max())
    if low < TRIPLE_TEMPERATURE or high > CRITICAL_TEMPERATURE:
        return (f'temperature {low if low < TRIPLE_TEMPERATURE else high:.6g} K lies outside {TRIPLE_TEMPERATURE:g} to '
                f'{CRITICAL_TEMPERATURE:g} K, the range of the saturation pressure of liquid water')
    return ''


def saturation_pressure(temperature):
    """Saturation pressure of water [Pa] at T [K] (number or array); ValueError outside 273.16 to 647.096 K."""
    problem = temperature_problem(temperature)
    if problem:
        raise ValueError(problem)
    values = np.asarray(temperature, dtype=np.float64)
    distance = 1.0 - values / CRITICAL_TEMPERATURE
    exponent = sum(coefficient * distance ** power for coefficient, power in _SATURATION_TERMS)
    pressure = CRITICAL_PRESSURE * np.exp(CRITICAL_TEMPERATURE / values * exponent)
    return float(pressure) if pressure.ndim == 0 else pressure


def diffusivity(prefactor, energy, temperature):
    """D = D_0 exp(-E_D / (R T)) [m^2/s]."""
    return prefactor * np.exp(-energy / (GAS_CONSTANT * temperature))


def solubility(prefactor, energy, temperature):
    """S = S_0 exp(+E_S / (R T)) [kg/(m^3 Pa)]: E_S > 0 (dissolving releases heat) makes S fall with temperature."""
    return prefactor * np.exp(energy / (GAS_CONSTANT * temperature))


class ClimateSteps:
    """Consecutive climates: rows (duration [s] > 0, temperature [K], relative humidity [0, 1]) from t = 0. hold: each
    row's values from its start on (a jump); ramp: linear in time from the values of the row before to its own, reached
    at its end (the first row is constant). After the last row its values stay."""

    def __init__(self, rows, transition=HOLD):
        rows = [tuple(float(value) for value in row) for row in rows]
        problem = steps_problem(rows)
        if problem:
            raise ValueError(problem)
        if transition not in TRANSITIONS:
            raise ValueError(f"transition must be one of {', '.join(TRANSITIONS)}, got {transition!r}")
        self.transition = transition
        self.durations, self.temperatures, self.humidities = (np.array(column) for column in zip(*rows))
        self.ends = np.cumsum(self.durations)

    @property
    def duration(self) -> float:
        return float(self.ends[-1])

    def _row(self, time) -> int:
        """Row whose interval (start, end] holds `time` (an implicit step ending on a jump still belongs to the row
        before it)."""
        slack = 1e-9 * self.duration
        return min(int(np.searchsorted(self.ends, time - slack, side='left')), self.ends.size - 1)

    def at(self, time) -> tuple:
        """(temperature [K], relative humidity) at `time` [s], the end of a time step."""
        row = self._row(time)
        temperature, humidity = float(self.temperatures[row]), float(self.humidities[row])
        if self.transition == HOLD or row == 0:
            return temperature, humidity
        start = float(self.ends[row - 1])
        share = min(max((time - start) / float(self.durations[row]), 0.0), 1.0)
        return (float(self.temperatures[row - 1]) + share * (temperature - float(self.temperatures[row - 1])),
                float(self.humidities[row - 1]) + share * (humidity - float(self.humidities[row - 1])))

    def intervals(self, start, end, steps_per_row) -> list:
        """[(t0, t1), ...] covering [start, end]: cut at the row ends, each piece in equal parts of at most the row's
        duration / steps_per_row (after the last row: one part)."""
        slack = 1e-9 * max(self.duration, end - start)
        cuts = [start, *(float(cut) for cut in self.ends if start + slack < cut < end - slack), end]
        parts = []
        for low, high in zip(cuts[:-1], cuts[1:]):
            count = 1
            if low < self.duration - slack:
                longest = float(self.durations[self._row(high)]) / steps_per_row
                count = max(math.ceil((high - low) / longest - 1e-6), 1)
            edges = [low + (high - low) * index / count for index in range(count)] + [high]
            parts.extend(zip(edges[:-1], edges[1:]))
        return parts


def steps_problem(rows) -> str:
    """'' for usable ClimateSteps rows, else what is wrong with the first bad one."""
    if not rows:
        return 'the climate steps have no row'
    for number, (duration, temperature, humidity) in enumerate(rows, start=1):
        if not (math.isfinite(duration) and duration > 0.0):
            return f'climate step {number}: the duration must be > 0 s, got {duration:g}'
        problem = temperature_problem(temperature)
        if problem:
            return f'climate step {number}: {problem}'
        if not 0.0 <= humidity <= 1.0:
            return f'climate step {number}: the relative humidity must lie in 0 to 1 (not percent), got {humidity:g}'
    return ''
