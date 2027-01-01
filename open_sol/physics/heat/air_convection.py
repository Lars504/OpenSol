"""Heat transfer coefficient of a surface that follows its own temperature: ConvectionLaw (an expression h(T), or
natural convection in still air by the published correlations of natural_coefficient) for nonlinear.ConvectionTerm."""
# Correlations Nu(Ra), Ra = g beta |T_s - T_ext| L^3 / (nu a), properties at the film temperature (T_s + T_ext) / 2:
#   vertical plate, height L     S. W. Churchill and H. H. S. Chu, Int. J. Heat Mass Transfer 18, 1323 (1975): mean over
#                                the height; their laminar form up to Ra = 1e9, above it the form for every Ra (<=
#                                1e12), 30 % higher there: joined by Nu ~ Ra, which meets it at Ra = 1.5e9, so that h
#                                has no jump
#   horizontal cylinder, dia. L  S. W. Churchill and H. H. S. Chu, Int. J. Heat Mass Transfer 18, 1049 (1975),
#                                Ra <= 1e12
#   horizontal plate             W. H. McAdams, Heat Transmission, 3rd ed. (1954), with L = area / perimeter (Incropera
#                                et al., Fundamentals of Heat and Mass Transfer, 6th ed., eqs. 9.30 - 9.32): warm side
#                                up 0.54 Ra^(1/4) (1e4 - 1e7) and 0.15 Ra^(1/3) (1e7 - 1e11), warm side down 0.27
#                                Ra^(1/4) (1e5 - 1e10). A surface colder than the air behaves as the other side.
# Air: U.S. Standard Atmosphere (1976): Sutherland viscosity, conductivity, cp = 3.5 R / M and the ideal gas.
import math

import numpy as np

from ...core.backend import array_module_of, to_host
from .nonlinear import bounded_point, slope_of

ATMOSPHERE = 101325.0                        # Pa
STANDARD_GRAVITY = 9.80665                   # m/s^2
_SPECIFIC_GAS_CONSTANT = 8314.32 / 28.9644   # J/(kg K), the values of the 1976 atmosphere
_SPECIFIC_HEAT = 3.5 * _SPECIFIC_GAS_CONSTANT
AIR_RANGE = (200.0, 800.0)   # K, film temperature: cp rises by 9 % up to the upper end, h by about 2 %

VERTICAL_PLATE, PLATE_UP, PLATE_DOWN, CYLINDER = SHAPES = (
    'air_vertical_plate', 'air_horizontal_plate_up', 'air_horizontal_plate_down', 'air_horizontal_cylinder')
_LAMINAR_RAYLEIGH = 1e9
RAYLEIGH_RANGE = {VERTICAL_PLATE: (0.0, 1e12), PLATE_UP: (1e4, 1e11), PLATE_DOWN: (1e5, 1e10), CYLINDER: (0.0, 1e12)}
_OTHER_SIDE = {PLATE_UP: PLATE_DOWN, PLATE_DOWN: PLATE_UP}


def air_properties(temperature, pressure=ATMOSPHERE) -> tuple:
    """(kinematic viscosity [m^2/s], thermal conductivity [W/(m K)], Prandtl number) of dry air."""
    viscosity = 1.458e-6 * temperature ** 1.5 / (temperature + 110.4)
    conductivity = 2.64638e-3 * temperature ** 1.5 / (temperature + 245.4 * 10.0 ** (-12.0 / temperature))
    density = pressure / (_SPECIFIC_GAS_CONSTANT * temperature)
    return viscosity / density, conductivity, viscosity * _SPECIFIC_HEAT / conductivity


def _rayleigh(temperature, ambient, length, pressure) -> tuple:
    film = 0.5 * (temperature + ambient)
    viscosity, conductivity, prandtl = air_properties(film, pressure)
    rayleigh = STANDARD_GRAVITY * abs(temperature - ambient) * length ** 3 * prandtl / (film * viscosity ** 2)
    return rayleigh, conductivity, prandtl


def _nusselt(shape, rayleigh, prandtl, xp):
    if shape == VERTICAL_PLATE:
        fluid = 1.0 + (0.492 / prandtl) ** (9.0 / 16.0)
        above = xp.maximum(rayleigh / _LAMINAR_RAYLEIGH, 1.0)
        laminar = 0.68 + 0.670 * (rayleigh / above) ** 0.25 / fluid ** (4.0 / 9.0)
        every = (0.825 + 0.387 * rayleigh ** (1.0 / 6.0) / fluid ** (8.0 / 27.0)) ** 2
        return xp.where(above > 1.0, xp.minimum(laminar * above, every), laminar)
    if shape == CYLINDER:
        return (0.60 + 0.387 * rayleigh ** (1.0 / 6.0)
                / (1.0 + (0.559 / prandtl) ** (9.0 / 16.0)) ** (8.0 / 27.0)) ** 2
    if shape == PLATE_UP:   # the larger of the two: no jump where the ranges meet (they cross at Ra = 4.7e6)
        return xp.maximum(0.54 * rayleigh ** 0.25, 0.15 * rayleigh ** (1.0 / 3.0))
    return 0.27 * rayleigh ** 0.25


def natural_coefficient(shape, temperature, ambient, length, pressure=ATMOSPHERE):
    """h [W/(m^2 K)] of a surface at `temperature` [K] (array) in still air at `ambient` [K]: one of SHAPES with its
    characteristic length [m] (height; area / perimeter; diameter)."""
    xp = array_module_of(temperature)
    rayleigh, conductivity, prandtl = _rayleigh(temperature, ambient, length, pressure)
    nusselt = _nusselt(shape, rayleigh, prandtl, xp)
    if shape in _OTHER_SIDE:
        nusselt = xp.where(temperature >= ambient, nusselt, _nusselt(_OTHER_SIDE[shape], rayleigh, prandtl, xp))
    return nusselt * conductivity / length


class ConvectionLaw:
    """q(T) = h(T) (T - T_ext) [W/m^2]: `function` gives h at an array of surface temperatures (any backend); `label`
    names the feature in the error of a value that is not finite and >= 0."""

    def __init__(self, function, ambient, label):
        self.function, self.reference, self.label = function, float(ambient), str(label)
        self.warned = False

    advance = staticmethod(bounded_point)

    def coefficient(self, temperature):
        xp = array_module_of(temperature)
        values = xp.broadcast_to(xp.asarray(self.function(temperature), dtype=np.float64), temperature.shape)
        wrong = ~(xp.isfinite(values) & (values >= 0.0))
        if bool(xp.any(wrong)):
            raise RuntimeError(f'{self.label}: h must stay finite and >= 0, but it is '
                               f'{float(to_host(values[wrong][0])):.4g} W/(m^2 K) at a surface temperature of '
                               f'{float(to_host(temperature[wrong][0])):.6g} K: check the expression in that range')
        return values

    def _loss(self, temperature):
        return self.coefficient(temperature) * (temperature - self.reference)

    def linearise(self, temperature) -> tuple:
        """(slope, loss): dq/dT, or h itself where h falls so fast with T that q does."""
        xp = array_module_of(temperature)
        loss, slope = self._loss(temperature), slope_of(self._loss, temperature)
        return xp.where(slope > 0.0, slope, self.coefficient(temperature)), loss

    def range_problem(self, temperature) -> str:
        """Text where the solved temperatures leave the range of the law, once; '' inside it."""
        return ''


class AirLaw(ConvectionLaw):
    """Natural convection in still air (natural_coefficient)."""

    def __init__(self, shape, length, ambient, label, pressure=ATMOSPHERE):
        if shape not in SHAPES or not (length > 0.0 and math.isfinite(length) and pressure > 0.0):
            raise ValueError(f'{label}: natural convection needs one of {", ".join(SHAPES)}, a length > 0 and a '
                             f'pressure > 0, got {shape!r}, {length}, {pressure}')
        self.shape, self.length, self.pressure = shape, float(length), float(pressure)
        super().__init__(lambda temperature: natural_coefficient(shape, temperature, self.reference, self.length,
                                                                 self.pressure), ambient, label)

    def range_problem(self, temperature) -> str:
        if self.warned:
            return ''
        xp = array_module_of(temperature)
        rayleigh, _, _ = _rayleigh(temperature, self.reference, self.length, self.pressure)
        most, film_low, film_high = (float(value) for value in to_host(xp.stack((
            xp.max(rayleigh), xp.min(temperature), xp.max(temperature)))))
        film_low, film_high = (0.5 * (value + self.reference) for value in (film_low, film_high))
        low, high = RAYLEIGH_RANGE[self.shape]
        problems = []
        if most > high or most < low:
            problems.append(f'the Rayleigh number reaches {most:.3g}, the formula holds from {low:g} to {high:g}')
        if film_low < AIR_RANGE[0] or film_high > AIR_RANGE[1]:
            problems.append(f'the mean of surface and air temperature is {film_low:.4g} to {film_high:.4g} K, the air '
                            f'data hold from {AIR_RANGE[0]:g} to {AIR_RANGE[1]:g} K')
        if not problems:
            return ''
        self.warned = True
        return (f'{self.label}: natural convection outside its range ({"; ".join(problems)}): h is an extrapolation '
                '(check length, or give h as a number or an expression of T)')
