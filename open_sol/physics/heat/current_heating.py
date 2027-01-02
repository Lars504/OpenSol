"""Heat of a current that flows along a bar, through its drawn section (feature current_heating): CurrentTerm of the
Newton loop (nonlinear), SectionConductivity (sigma per cell and its slope) and ResistivityLaw."""
# The voltage per length E is the same over the section, so the current shares as the local conductivity says:
#   E = I / S, S = int sigma(T) dA, heat sigma(T) E^2, heat per length I^2 / S.
# Newton: d(sigma E^2) = E^2 sigma' dT - 2 E^2 sigma dS / S, dS = int sigma' dT dA. Where the conductivity falls with
# the temperature (metals) the first part is a loss -E^2 sigma' >= 0 in the matrix, the second (the current moves on,
# and the voltage rises) one number z of the loop. Where it rises (a thermistor) the first part would take from the
# diagonal: its mean over the section stands in for it, so that a uniform temperature is exact; the rounds find the rest
# (StateTerm.missed).
import math

import numpy as np

from ...core.backend import array_module_of, to_host
from .nonlinear import StateTerm, bounded_point, largest_share, slope_of

REFERENCE_TEMPERATURE = 293.15   # K: of a temperature coefficient stated without its own (data sheets: 20 C)


class ResistivityLaw:
    """sigma(T) = sigma_ref / (1 + alpha (T - T_ref)) per cell (arrays, or numbers)."""

    def __init__(self, conductivity, coefficient, reference):
        self.conductivity, self.coefficient, self.reference = conductivity, coefficient, reference

    def __call__(self, temperature):
        return self.conductivity / (1.0 + self.coefficient * (temperature - self.reference))


class SectionConductivity:
    """sigma [S/m] over the cells of a section from `parts` [(positions in the section, function(T at them))];
    `label` names the feature in the error of a value that is not finite and >= 0."""

    def __init__(self, parts, label):
        self.parts, self.label = parts, label

    def __call__(self, temperature):
        xp = array_module_of(temperature)
        values = xp.zeros(temperature.shape)
        for positions, function in self.parts:
            values[positions] = function(temperature[positions])
        wrong = ~(xp.isfinite(values) & (values >= 0.0))
        if bool(xp.any(wrong)):
            raise RuntimeError(f'{self.label}: the conductivity must stay finite and >= 0, but it is '
                               f'{float(to_host(values[wrong][0])):.4g} S/m at '
                               f'{float(to_host(temperature[wrong][0])):.6g} K: the temperature is '
                               'outside the range of sigma_dc or of the temperature coefficient')
        return values


class CurrentTerm(StateTerm):
    """The heat of `current` [A] through the cells of a state_sites.SectionSite / ElementSite. share: the part of the
    whole bar that is drawn (1/2 per mirror plane it meets)."""

    radiating = False
    heats = True
    runaway = ('the heat of the current grows faster with the temperature than the cooling, because the resistance '
               'rises. Lower the current, enlarge the section or improve the cooling')

    def __init__(self, site, conductivity, current, share, label):
        super().__init__(site, law=None)
        self.conductivity, self.current, self.share, self.label = conductivity, float(current), float(share), label
        self._follows = self._in_operator = False

    def read(self) -> tuple:
        solved = self.solved = self.site.temperature()
        xp = array_module_of(solved)
        moved = xp.zeros(()) if self.point is None else xp.max(xp.abs(solved - self.point))
        low, high, moved = (float(value) for value in to_host(xp.stack((xp.min(solved), xp.max(solved), moved))))
        if self.point is None:
            return math.inf, low, high
        return (moved / abs(high) if self._follows else 0.0), low, high

    def linearise(self) -> None:
        point = self.point = self.solved if self.point is None else bounded_point(self.point, self.solved)
        xp = array_module_of(point)
        sigma, slope = self.conductivity(point), slope_of(self.conductivity, point)
        conductance, falling, rising, steepest = (float(value) for value in to_host(xp.stack((
            xp.sum(sigma * self.site.area), xp.max(-slope), xp.max(slope),
            xp.max(xp.abs(slope) / xp.maximum(sigma, 1e-300))))))
        if not conductance > 0.0:
            raise RuntimeError(f'{self.label}: no part of the section conducts (the integral of sigma_dc is 0)')
        self._follows = falling > 0.0 or rising > 0.0
        squared = (self.current * self.share / conductance) ** 2
        self._heat = squared * sigma
        if self._started is None:
            self._started = self._heat
        self._inflow = 0.0
        self.unknowns = int(self._follows)   # none: a source like any other, the operator stays
        if self._follows:
            self._loss_slope = squared * xp.maximum(-slope, 0.0)
            self.site.write(point, self._loss_slope, xp.zeros(point.shape))
        elif self._in_operator:
            self.site.clear()
        self._in_operator = self._follows
        self.site.write_heat(self._heat)
        self._scale = 1.0 / steepest if steepest > 0.0 else 1.0   # K: z as the temperature that changes sigma so
        self._weights = -xp.where(slope > 0.0, 1.0, 2.0) * slope * self.site.area / conductance * self._scale

    def response(self) -> np.ndarray:
        xp = array_module_of(self.point)
        return np.array([float(xp.sum(self._weights * (self.site.temperature() - self.point)))])

    def add_inflow(self, z, load) -> None:
        self._inflow = self._heat * (float(z[0]) / self._scale)
        self.site.add_inflow(self._inflow, load)

    def missed(self) -> float:
        if not self._follows:
            return 0.0
        sigma, conductance = self._section(self.solved)
        actual = (self.current * self.share / conductance) ** 2 * sigma
        return largest_share(actual - (self._heat - self._loss_slope * (self.solved - self.point) + self._inflow),
                             actual - self._started)

    def _section(self, temperature) -> tuple:
        """(sigma per cell, its integral over the drawn section S [S m]) at these temperatures."""
        sigma = self.conductivity(temperature)
        return sigma, float(array_module_of(sigma).sum(sigma * self.site.area))

    def totals(self) -> tuple:
        """(heat [W/m], voltage [V/m], resistance [ohm/m]) per length of the whole bar at the present temperature."""
        resistance = self.share / self._section(self.site.temperature())[1]
        return self.current ** 2 * resistance, self.current * resistance, resistance
