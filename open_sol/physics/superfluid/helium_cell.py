"""A closed cell with a given amount of helium-4: doses of gas from a known volume at room temperature shared between
the films on all walls, the gas and a pool at the bottom; plain formulas for the chemical potential of the film on a
sample. SI numbers."""
# mu <= 0 [m^2/s^2]: chemical potential per mass, 0 at the surface of a pool at the bottom of the cell. A flat film at
# the height z above that level, D(h) = alpha / (h^3 (1 + h / l)) (laws.VanDerWaals; l = infinity: the plain law):
#   D(h) = g z - mu.                                                                                               (1)
# Helium given by n fills of a volume V_l at p, T_l (ideal gas, R = k_B / m_4):  m = n p V_l / (R T_l).            (2)
# Balance:  m = rho A <h>(mu) + p(mu) V / (R T) + rho V_pool,   p(mu) = p_sat(T) exp(mu / (R T)).                  (3)
# A = adsorbing area, spread evenly over the heights 0 .. H of the cell: <h> = (1 / H) int_0^(H - L) h dz above a pool
# of level L = V_pool H / V, its bare part being under the pool. Without H every wall is at the height of the sample and
# L = 0.
# V_pool = 0 as long as the right side at mu = 0 exceeds m, else mu = 0. The right side falls with -mu: root in ln(-mu),
# which resolves mu near saturation relative to itself.
# Mean of h over deficits a .. b (D = a + g z), without cancellation for a -> b:
#   plain      (3/2) alpha^(1/3) (x + y) / (x^2 + x y + y^2),   x = b^(1/3), y = a^(1/3);
#   retarded   int h dD = alpha int w^2 (3 w + 4 q) / (w + q)^2 dw,   w = 1 / h, q = 1 / l,  smooth in ln(w + q): Gauss.
#              (h ~ z^(-1/4) at the pool, z^(-1/3) for thinner films: no power of z is smooth over both.)
# Left out: the gas displaced by the liquid, its height dependence and non-ideality (some per cent of the gas near
# 2.17 K), bends of the walls, helium in corners and capillaries. The drawn film is a test body: it is not in (3).
import math
from dataclasses import dataclass, fields, replace

import numpy as np

from .helium_data import SPECIFIC_GAS_CONSTANT, vapour_pressure
from .laws import VanDerWaals, atomic_layers, pressure_deficit

MEASURED_POINT, CELL_AREA = 'measured_point', 'cell_area'
AREA_SOURCES = (MEASURED_POINT, CELL_AREA)
LEAST_PRESSURE = 1e-9                     # [Pa] saturated pressure below which no gauge reads a gas (T about 0.27 K)
_LEAST_POTENTIAL = 1e-30                  # [m^2/s^2] -mu below it: saturated
_GAUSS = tuple(0.5 * (values + shift) for values, shift in zip(np.polynomial.legendre.leggauss(48), (1.0, 0.0)))
_NM = 1e-9
_OPTIONAL = ('cell_height', 'cell_alpha', 'measured_temperature', 'measured_density')
_OF_SOURCE = {'measured_fills': MEASURED_POINT, 'measured_thickness': MEASURED_POINT, 'cell_area': CELL_AREA}


@dataclass(frozen=True)
class HeliumDose:
    """How helium is given to a cell, and what the cell is. measured_temperature [K] / measured_density [kg/m^3] of the
    measured point: None = those of the model; area_from decides which of measured_* and cell_area is read."""
    fill_pressure: float                  # [Pa]
    fill_volume: float                    # [m^3]
    fill_temperature: float               # [K]
    cell_volume: float                    # [m^3]
    sample_height: float                  # [m] of the origin of the drawing above the bottom of the cell
    area_from: str = MEASURED_POINT
    measured_fills: float | None = None
    measured_thickness: float | None = None                                                                    # [m]
    cell_area: float | None = None        # [m^2]
    cell_height: float | None = None      # [m]
    cell_alpha: float | None = None       # [m^5/s^2] of the walls, None: that of the sample
    measured_temperature: float | None = None
    measured_density: float | None = None

    def __post_init__(self):
        if self.area_from not in AREA_SOURCES:
            raise ValueError(f"helium dose: area_from must be one of {', '.join(AREA_SOURCES)}, got {self.area_from!r}")
        for entry in fields(self):
            value = getattr(self, entry.name)
            if entry.name == 'area_from' or _OF_SOURCE.get(entry.name, self.area_from) != self.area_from:
                continue
            if value is None and entry.name in _OPTIONAL:
                continue
            least_included = entry.name == 'measured_temperature'
            if value is None or not math.isfinite(value) or value < 0.0 or (value == 0.0 and not least_included):
                raise ValueError(f'helium dose: {entry.name} must be > 0, got {value!r}')
        if self.cell_height is not None and self.sample_height > self.cell_height:
            raise ValueError(f'helium dose: sample_height {self.sample_height:.4g} m lies above the top of the cell '
                             f'(cell_height {self.cell_height:.4g} m)')

    def mass(self, fills) -> float:
        """[kg] of helium in `fills` fills (2)."""
        if not (math.isfinite(fills) and fills > 0.0):
            raise ValueError(f'helium dose: fills must be > 0, got {fills!r}: without helium there is no film')
        return fills * self.fill_pressure * self.fill_volume / (SPECIFIC_GAS_CONSTANT * self.fill_temperature)


@dataclass(frozen=True)
class CellState:
    """Where the helium of a cell is."""
    chemical_potential: float             # mu [m^2/s^2] <= 0
    level: float                          # [m] of the pool above the bottom (0 without cell_height)
    thickness: float                      # [m] of a flat film on the sample at sample_height
    saturated_thickness: float            # [m] there at mu = 0, no pool above the bottom
    films: float                          # [kg]
    gas: float
    pool: float
    pressure: float                       # [Pa] of the gas
    area: float                           # [m^2] adsorbing

    def scalars(self) -> dict:
        """The scalar outputs of the film types for a dose."""
        return {'helium_chemical_potential': self.chemical_potential, 'gas_pressure': self.pressure,
                'helium_in_films': self.films, 'helium_in_gas': self.gas, 'helium_in_pool': self.pool,
                'adsorbing_area': self.area, 'saturated_thickness': self.saturated_thickness}


def gas_deficit(pressure, temperature) -> float:
    """-mu [m^2/s^2] = (k_B T / m_4) ln(p_sat(T) / p) of gas at an absolute pressure [Pa]; ValueError without a usable
    vapour and at saturation."""
    saturated = float(vapour_pressure(temperature))
    if saturated < LEAST_PRESSURE:
        raise ValueError(f'gas_pressure: at {temperature:g} K no vapour is left (saturated pressure {saturated:.3g} '
                         'Pa): the pressure says nothing about the film. Give the helium as helium_dose')
    if not pressure < saturated:
        raise ValueError(f'gas_pressure {pressure:.6g} Pa must lie below the saturated vapour pressure {saturated:.6g} '
                         f'Pa at {temperature:g} K: at saturation the film grows without limit and liquid collects')
    return float(pressure_deficit(pressure / saturated, temperature))


def gas_density(temperature, chemical_potential) -> tuple:
    """(p [Pa], density [kg/m^3]) of the gas over a film at mu <= 0; 0 where nothing evaporates."""
    if temperature == 0.0:
        return 0.0, 0.0
    thermal = SPECIFIC_GAS_CONSTANT * temperature
    pressure = float(vapour_pressure(temperature)) * math.exp(chemical_potential / thermal)
    return pressure, pressure / thermal


def mean_thickness(law, lowest, highest) -> float:
    """[m] mean equilibrium thickness of a VanDerWaals law (numbers) over deficits D from lowest >= 0 to highest > 0
    [m^2/s^2] (module header)."""
    alpha, length = float(law.alpha), law.retardation_length
    if length is None:
        x, y = np.cbrt(highest), np.cbrt(lowest)
        return float(1.5 * np.cbrt(alpha) * (x + y) / (x * x + x * y + y * y))
    q = 1.0 / float(length)
    last = 1.0 / float(law.equilibrium_thickness(highest))
    first = 1.0 / float(law.equilibrium_thickness(lowest)) if lowest > 0.0 else 0.0
    span = math.log1p(max(last - first, 0.0) / (first + q))
    places, weights = _GAUSS
    grown = (first + q) * np.exp(span * places)                              # w + q
    w = first + (first + q) * np.expm1(span * places)
    mean = weights @ (w ** 2 * (3.0 * w + 4.0 * q) / grown ** 2 * np.exp(span * places))
    mean *= span / math.expm1(span) if span > 0.0 else 1.0                   # mean of h dD / (alpha dw) over w
    slope = (first * last * (first ** 2 + first * last + last ** 2)
             + q * (first + last) * (first ** 2 + last ** 2)) / ((first + q) * (last + q))        # (b - a) / (alpha dw)
    return float(mean / slope)


@dataclass(frozen=True, eq=False)
class HeliumCell:
    """A cell at one temperature. law: laws.VanDerWaals (numbers) of its walls."""
    law: VanDerWaals
    density: float                        # of the liquid [kg/m^3]
    temperature: float                    # [K]
    volume: float                         # [m^3]
    sample_height: float                  # [m]
    height: float | None                  # [m]
    gravity: float

    def __post_init__(self):
        if not self.gravity > 0.0:
            raise ValueError('helium dose: needs gravity > 0, which collects the helium above saturation at the bottom')

    def film_height(self, chemical_potential, level=0.0) -> float:
        """<h> [m]: volume of the films per area A."""
        if self.height is None:
            return float(self.law.equilibrium_thickness(self.gravity * self.sample_height - chemical_potential))
        above = self.height - level
        if not above > 0.0:
            return 0.0
        return above / self.height * mean_thickness(self.law, -chemical_potential,
                                                    self.gravity * above - chemical_potential)

    def gas_mass(self, chemical_potential) -> float:
        """[kg]."""
        return self.volume * gas_density(self.temperature, chemical_potential)[1]

    def adsorbed(self, area, chemical_potential, level=0.0) -> float:
        """[kg] in films and gas."""
        return self.density * area * self.film_height(chemical_potential, level) + self.gas_mass(chemical_potential)

    def level(self, pool) -> float:
        """[m] of a pool [m^3]."""
        return 0.0 if self.height is None else pool * self.height / self.volume

    def measured_area(self, mass, thickness, sample) -> float:
        """A [m^2] of (3) from the thickness [m] that a mass [kg] gave on the sample (its law), without a pool."""
        pull = self.gravity * self.sample_height
        saturated = float(sample.equilibrium_thickness(pull))
        if not thickness < saturated:
            raise ValueError(f'helium dose: measured_thickness {thickness / _NM:.4g} nm is not below the saturated '
                             f'film of {saturated / _NM:.4g} nm at {self.sample_height:.4g} m above the bottom: more '
                             'helium only fills the pool, such a point says nothing about the area')
        _check_layer(thickness, self.density, 'measured_thickness')
        mu = pull + float(sample.chemical_potential(thickness))
        gas = self.gas_mass(mu)
        if not mass > gas:
            raise ValueError(f'helium dose: at {self.temperature:g} K the gas in the cell takes {gas:.4g} kg, the '
                             f'measured fills hold only {mass:.4g} kg: nothing is left for a film of '
                             f'{thickness / _NM:.4g} nm. Give measured_temperature, the temperature at which it was '
                             'measured')
        return (mass - gas) / (self.density * self.film_height(mu))

    def balance(self, mass, area, sample) -> CellState:
        """CellState of (3) for a mass [kg] and an area [m^2]; sample: law of the film on the sample."""
        pull, layer = self.gravity * self.sample_height, 1.0 / float(atomic_layers(1.0, self.density))
        saturated = float(sample.equilibrium_thickness(pull))
        if area * self.film_height(0.0) >= self.volume:
            raise ValueError(f'helium dose: saturated films on {area:.4g} m^2 of walls would hold more liquid than the '
                             f'cell ({self.volume:.4g} m^3)')

        def missing(logarithm):
            return self.adsorbed(area, -math.exp(logarithm)) - mass
        if missing(math.log(_LEAST_POTENTIAL)) <= 0.0:
            mu, pool = 0.0, self._pool(mass, area)
        else:
            from scipy.optimize import brentq
            thinnest = -float(sample.chemical_potential(layer)) - pull       # -mu of one atomic layer on the sample
            if not (thinnest > _LEAST_POTENTIAL and missing(math.log(thinnest)) < 0.0):
                raise ValueError(f'helium dose: {mass:.4g} kg of helium give the sample less than one atomic layer '
                                 f'({layer / _NM:.2g} nm), too little for a film' + self._gas_text())
            mu = -math.exp(brentq(missing, math.log(_LEAST_POTENTIAL), math.log(thinnest), xtol=1e-15, rtol=1e-15))
            pool = 0.0
        level = self.level(pool)
        return CellState(chemical_potential=mu, level=level, saturated_thickness=saturated,
                         thickness=float(sample.equilibrium_thickness(pull - self.gravity * level - mu)),
                         films=self.density * area * self.film_height(mu, level), gas=self.gas_mass(mu),
                         pool=self.density * pool, pressure=gas_density(self.temperature, mu)[0], area=area)

    def _pool(self, mass, area) -> float:
        """[m^3] of the pool at mu = 0."""
        if self.height is None:
            pool = max(mass - self.adsorbed(area, 0.0), 0.0) / self.density
            if pool > self.volume:
                raise ValueError(f'helium dose: {pool:.4g} m^3 of liquid do not fit into the cell '
                                 f'({self.volume:.4g} m^3)')
            return pool

        def surplus(pool):
            return self.adsorbed(area, 0.0, self.level(pool)) + self.density * pool - mass
        submerged = self.volume * self.sample_height / self.height
        if surplus(submerged) <= 0.0:
            raise ValueError(f'helium dose: the pool rises above the sample ({self.sample_height:.4g} m above the '
                             f'bottom, {submerged:.4g} m^3 of liquid): the sample is submerged and has no film')
        if surplus(0.0) >= 0.0:
            return 0.0
        from scipy.optimize import brentq
        return brentq(surplus, 0.0, submerged, xtol=1e-16 * submerged, rtol=1e-15)

    def _gas_text(self) -> str:
        gas = self.gas_mass(0.0)
        return f'; at {self.temperature:g} K the saturated gas alone holds {gas:.4g} kg' if gas > 0.0 else ''


def _check_layer(thickness, density, name) -> None:
    if atomic_layers(thickness, density) < 1.0:
        raise ValueError(f'helium dose: {name} {thickness / _NM:.3g} nm is less than one atomic layer: no liquid film')


def dose_state(dose, fills, alpha, retardation_length, *, density, temperature, gravity) -> CellState:
    """CellState after `fills` fills of a HeliumDose. alpha [m^5/s^2]: of the film on the sample; None: the drawing has
    several, then cell_alpha stands for the sample too. density [kg/m^3] and temperature [K] of the liquid."""
    if alpha is None and dose.cell_alpha is None:
        raise ValueError('helium dose: the drawn film lies on solids with different van der Waals coefficients: give '
                         'cell_alpha, the coefficient of the walls of the cell')
    walls = VanDerWaals(alpha if dose.cell_alpha is None else dose.cell_alpha, retardation_length)
    sample = walls if alpha is None else VanDerWaals(alpha, retardation_length)
    cell = HeliumCell(walls, density, temperature, dose.cell_volume, dose.sample_height, dose.cell_height, gravity)
    mass = dose.mass(fills)
    if dose.area_from == CELL_AREA:
        area = dose.cell_area
    else:
        at_point = replace(
            cell, temperature=temperature if dose.measured_temperature is None else dose.measured_temperature,
            density=density if dose.measured_density is None else dose.measured_density)
        area = at_point.measured_area(dose.mass(dose.measured_fills), dose.measured_thickness, sample)
    return cell.balance(mass, area, sample)
