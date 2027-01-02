"""Steady evaporation of a superfluid film that a warm solid heats: the heat the film takes from the solid at every
place as a law q(T) for a heat physics (heat.surface_law), the mass that evaporates, and the superflow that brings it
back; the same exchange in a run in time (GasExchange). Host numpy."""
# The film at rest has one chemical potential mu_0 per film part, whatever its temperature T(x) (thermal: film at rest).
# The vapour in equilibrium with it obeys d(mu_0) = 0 = -s_v dT + dp / rho_v along the film, with
# h_v - mu_0 = L_f + T s:
#   d ln p_eq / dT = (L_f(T) + T s(T)) / (R T^2),   L_f(T) + T s(T) = L_f(T0) + T0 s(T0) + (5/2) R (T - T0)
# (enthalpy of an ideal monatomic gas; L_f is the latent heat at fixed mu_0, not that along the line of the bulk
# liquid). Integrated, with b = (L_f(T0) + T0 s(T0)) / (R T0) - 5/2, tau = T / T0, L_f(T0) = L_bulk - mu_0:
#   p_eq = p_0 tau^(5/2) exp(b (1 - 1 / tau)),   p_0 = p_sat(T0) exp(mu_0 / (R T0))
# mu_0 counts from the surface of the bath of a reservoir_height: the weight of the gas column up to the film,
# g H / (R T0) (5e-4 at 0.1 m and 1 K), is left out, as in thermal.
# It needs values at T0 only and is the same as p_sat(T) exp((mu_0 + int s dT) / (R T)) of helium_data where the gas is
# ideal (they differ by less than 1 % up to 0.2 K above T0 <= 1.2 K, by 4 % at the worst below T_MAX).
#
# Exchange with a gas at rest at p_g, T0 (Hertz-Knudsen, accommodation beta for mass and energy; thermal):
#   J = nu_e(T) - nu_g,   nu_e = beta p_eq / sqrt(2 pi R T) = nu_0 tau^2 exp(b (1 - 1 / tau)),   nu_g = x nu_0
#   q = 2 R (T nu_e - T0 nu_g) - mu J,   mu = (5/2) R T0 - L_f(T0) - T0 s(T0) = -b R T0    (atoms at rest in vacuum: 0)
# q = energy the gas carries off less that which the superflow, at mu and without entropy, brings. Small theta = T - T0,
# x = 1: J = K L* theta / T0 + K s theta, q = (L* + T0 s) J + 2 nu_0 R theta with K, L* of thermal, exactly. q rises
# with T.
#
# Solid and film: q = G (T_s - T), G the substrate_conductance (without that feature T = T_s). The heat physics asks for
# q and dq/dT_s at T_s; T follows from the scalar equation. With a conductance that grows as T^3 (thermal.CUBIC) the
# flux is G (T_s^4 - T^4) / (4 T0^3) as in a run in time (heating.py), with the slopes G (T_s / T0)^3 and G (T / T0)^3.
# Above T_MAX and below LOWEST x T0 the law goes on along its tangent: only iterates get there, a solution there is
# refused.
#
# Gas.  'reservoir': the cell keeps p_g = p_0 (x = 1). A film part then loses or gains helium for good, which a
#   held_edge must bring. 'closed': what evaporates in one place condenses in another. In a steady state no film PART
#   gains helium: int J dA = 0 on each, one x per part (parts share the gas; what differs between them is mu_0, moved by
#   R T0 ln x, which changes the other coefficients by about R T0 / L_f of x - 1 and is left out).
#   x is an unknown of the heat equation: a law that took it from the last iterate would converge as slowly as the
#   gas conducts (heat.surface_law solves for it with every temperature).
#
# Return flow v_s = grad chi with div(rho_s d v_s) = -J: weak form stiffness(rho_s d) chi = +load(J), chi largest where
# the film evaporates: helium flows towards the warm place. Its driving difference of mu is left out: without friction
# below a critical velocity none is needed. Helium in inner corners (corners.py "Steady evaporation") carries its share
# along the corner, int rho_s A chi' psi' ds; the exchange stays that of the faces, too large by what fillets round off.
#
# In time (GasExchange, used by heating.py) the film has mu = mu_0 + mu', mu' = everything in its phi equation but the
# pressure_signals and the damping, as in thermal: thickness, surface, flow, -int s dT. The gas is a reservoir at p_0, T0:
#   nu_e = nu_0 tau^2 exp(b (1 - 1 / tau) + mu' / (R T)),   J = nu_e - nu_0,
#   q = 2 R (T nu_e - T0 nu_0) + (b R T0 - mu') J
# J rises with mu', so the implicit step stays solvable; small mu', theta: thermal's J = K (F eta + L* theta / T0).
import math

import numpy as np

from ...model.definition_quantum import noticed_heating
from . import helium_data
from .helium_data import SPECIFIC_GAS_CONSTANT
from .thermal import CUBIC, span

CLOSED, RESERVOIR = 'closed', 'reservoir'
GASES = (CLOSED, RESERVOIR)
LOWEST = 0.3                               # x T0: below, the tangent of the law
SCALARS = ('film_heat', 'film_heat_carried', 'film_evaporation', 'film_temperature_max', 'film_return_speed')
_FILM_ROUNDS = 100                         # Newton steps for T of the film above G
_LEAST_GAS = 1e-6                          # smallest x of an iterate
_UNFED = 1e-3                         # net loss / evaporation of a part without held edge above which a warning follows


def gas_law(temperature, vapour, entropy, potential) -> tuple:
    """(nu_0 [kg/(m^2 s)], b) of the header at T0 [K]; vapour: (L_bulk, p_sat, beta), entropy s(T0), potential mu_0 (a
    number or per film part)."""
    latent_heat, pressure, accommodation = vapour
    thermal = SPECIFIC_GAS_CONSTANT * temperature
    rate = accommodation * pressure * np.exp(potential / thermal) / math.sqrt(2.0 * math.pi * thermal)
    return rate, (latent_heat - potential + temperature * entropy) / thermal - 2.5


def warmer_pressure(start, vapour, entropy, temperature) -> float:
    """p_eq [Pa] of the header at `temperature` [K] over bulk liquid from its values `vapour` and entropy at `start`."""
    warmer = temperature / start
    steepness = gas_law(start, vapour, entropy, 0.0)[1]
    return vapour[1] * warmer ** 2.5 * math.exp(steepness * (1.0 - 1.0 / warmer))


class GasExchange:
    """Evaporation and condensation of a film in time (header). part: film part of every element, potential: mu_0 of the
    parts at the start, vapour as in gas_law, temperature: T0 [K]."""

    def __init__(self, part, potential, vapour, temperature):
        self.start, self._part, self._gas_potential = temperature, part, np.asarray(potential, dtype=np.float64)
        rate, steepness = gas_law(temperature, vapour, float(helium_data.entropy(temperature)), self._gas_potential)
        self._rate, self._steepness = rate[part][:, None], steepness[part][:, None]
        self._shift = 0.0                      # mu_0 of the film at rest now - that of the gas

    def follow(self, potential) -> None:
        """Another film at rest: the gas stays as it is."""
        self._shift = (potential - self._gas_potential)[self._part][:, None]

    def exchange(self, theta, change) -> tuple:
        """(J [kg/(m^2 s)], dJ/dT, dJ/dmu', q [W/m^2], dq/dT, dq/dmu') at the quadrature points for a film at T0 + theta
        [K] and mu' (m, q) [m^2/s^2] against the film at rest now; q: heat that the exchange takes."""
        gas, start, change = SPECIFIC_GAS_CONSTANT, self.start, change + self._shift
        warm = start + theta
        flux = self._rate * np.expm1(2.0 * np.log1p(theta / start) + self._steepness * theta / warm + change / (gas * warm))
        emitted = flux + self._rate
        by_temperature = emitted * (2.0 + (self._steepness * start - change / gas) / warm) / warm
        by_potential = emitted / (gas * warm)
        beyond = gas * self._steepness * start - change                                        # -mu, atoms at rest: 0
        return (flux, by_temperature, by_potential, 2.0 * gas * (warm * flux + theta * self._rate) + beyond * flux,
                2.0 * gas * emitted + (2.0 * gas * warm + beyond) * by_temperature,
                (2.0 * gas * warm + beyond) * by_potential - flux)


class FilmEvaporation:
    """The surface law of a film solver (`solver.evaporation`) for a heat physics on its mesh; T0, L, p_sat, beta, s and
    G are those of the film's features at the setting T0, also when the waves have another temperature.
    plate_thickness [m]: planar film on a plate that the heat physics draws in the plane; None: the film lies on edges
    or faces. critical_velocity [m/s] or None."""

    needs_vapour = True                        # a subclass may do without evaporation

    def __init__(self, film, gas=CLOSED, *, plate_thickness=None, critical_velocity=None):
        if gas not in GASES:
            raise ValueError(f"{film.label}: the gas is one of {', '.join(GASES)}, got {gas!r}")
        model = film.film_heat
        if model is None or model.entropy is None or (self.needs_vapour and model.vapour is None):
            raise ValueError(f'{film.label}: the evaporation heat needs a film_temperature and an evaporation feature')
        if film.evaporation is not None:
            raise ValueError(f'{film.label}: a second heat physics takes the evaporation heat of this film; keep one')
        space = film.static_space
        if (plate_thickness is None) == (space.kind == 'planar'):
            raise ValueError(f'{film.label}: a planar film needs the plate thickness, a film on the surface of a drawn '
                             'solid takes none')
        self.film, self.gas = film, gas
        self.plate_thickness, self.critical_velocity = plate_thickness, critical_velocity
        self.temperature = model.start                                                         # T0 [K]
        self.vapour, self.entropy = model.vapour, model.entropy                                # at T0, kept
        self.entities, self.solids = space.element_entities, space.parent_elements
        self.part, self.areas = space.component_of_element, space.element_areas
        self.count = space.n_components
        self.part_areas = np.bincount(self.part, self.areas, minlength=self.count)
        self.conductance, self.cubic = self._conductance(model)
        self._potential = None                 # (parts,) mu_0 a coupling injected; None: ask the film
        self.gas_ratio = np.ones(self.count)   # x of the header
        self._point = None                     # the last linearisation
        self.evaporating = self.heat = self.film_temperatures = None  # J, q, T per film element of the settled solution
        self._flow = None                      # (film profile, J, velocity) of return_flow

    def _conductance(self, model) -> tuple:
        """((m,) G [W/(m^2 K)] at T0 in series between solid and film, None: equally warm; (m,) the part of G that grows
        as T^3, None without one)."""
        if not model.conductances:
            return None, None
        total = sum(value * self.film.elements_in(mask) for mask, value, _, _ in model.conductances)
        if not (total > 0.0).all():
            raise ValueError(f'{self.film.label}: substrate_conductance covers a part of the film only, so elsewhere '
                             'no heat would get from the solid into the film: select every coated object')
        cubic = [value * self.film.elements_in(mask) for mask, value, _, law in model.conductances if law == CUBIC]
        return total, sum(cubic) if cubic else None

    def _radiated(self, temperature) -> tuple:
        """(T^4 / (4 T0^3) [K], its slope (T / T0)^3); on along its tangent below LOWEST x T0, for iterates only."""
        inside = np.maximum(temperature, LOWEST * self.temperature)
        slope = (inside / self.temperature) ** 3
        return 0.25 * inside * slope + slope * (temperature - inside), slope

    def _into_film(self, solid, film, conductance, cubic) -> tuple:
        """(heat [W/m^2] from the solid at T_s into the film at T, its slope with T_s, that with -T)."""
        heat = conductance * (solid - film)
        if cubic is None:
            return heat, conductance, conductance
        (given, by_solid), (taken, by_film) = self._radiated(solid), self._radiated(film)
        return (heat + cubic * ((given - taken) - (solid - film)), conductance + cubic * (by_solid - 1.0),
                conductance + cubic * (by_film - 1.0))

    # ---- the law ----
    def _coefficients(self) -> tuple:
        """(nu_0 per part, b per part) of the header."""
        potential = self.film.profile.chemical_potential if self._potential is None else self._potential
        return gas_law(self.temperature, self.vapour, self.entropy, potential)

    def inject(self, potential) -> None:
        """mu_0 [m^2/s^2] per film part."""
        potential = np.asarray(potential, dtype=np.float64)
        if potential.shape != (self.count,) or not np.isfinite(potential).all():
            raise ValueError(f'{self.film.label}: the evaporation heat needs one finite chemical potential per film '
                             f'part, got {potential!r}')
        self._potential = potential.copy()

    def _exchange(self, temperature, rate, steepness, ratio) -> tuple:
        """(nu_e, nu_e', q, q') at the film temperature [K]; per element or whatever broadcasts."""
        start, gas = self.temperature, SPECIFIC_GAS_CONSTANT
        inside = np.clip(temperature, LOWEST * start, max(helium_data.T_MAX, start))
        relative = inside / start
        emitted = rate * relative ** 2 * np.exp(steepness * (1.0 - 1.0 / relative))
        slope = emitted * (2.0 + steepness / relative) / inside
        carried = 2.0 * inside + steepness * start
        heat = gas * (carried * emitted - (2.0 + steepness) * start * ratio * rate)
        heat_slope = gas * (2.0 * emitted + carried * slope)
        beyond = temperature - inside
        return emitted + slope * beyond, slope, heat + heat_slope * beyond, heat_slope

    def _film_at(self, solid, conductance, cubic, *coefficients) -> np.ndarray:
        """T [K] of the film with G (T_s - T) = q(T), or the law with T^4: Newton on a rising convex function, from the
        right after one step."""
        temperature = np.array(solid, dtype=np.float64)
        if conductance is None:
            return temperature
        for _ in range(_FILM_ROUNDS):
            _, _, heat, slope = self._exchange(temperature, *coefficients)
            given, _, taken = self._into_film(solid, temperature, conductance, cubic)
            step = (heat - given) / (slope + taken)   # an iterate may be hot: its rounding goes with it
            temperature = temperature - step
            if (np.abs(step) <= 1e-13 * np.maximum(self.temperature, np.abs(temperature))).all():
                return temperature
        raise RuntimeError(f'{self.film.label}: the temperature of the film above its boundary resistance does '
                           'not converge')

    def linearise(self, solid) -> tuple:
        """(q [W/m^2], dq/dT_s > 0 [W/(m^2 K)]) at T_s [K] per film element, for the present gas."""
        rate, steepness = (values[self.part] for values in self._coefficients())
        coefficients = rate, steepness, self.gas_ratio[self.part]
        film = self._film_at(solid, self.conductance, self.cubic, *coefficients)
        emitted, emitted_slope, heat, slope = self._exchange(film, *coefficients)
        gas_heat = SPECIFIC_GAS_CONSTANT * (2.0 + steepness) * self.temperature * rate               # -dq/dx at fixed T
        share, warmed, kept = 1.0, 0.0, 1.0    # dT/dT_s, dT/dx at fixed T_s, part of gas_heat that the solid gets
        if self.conductance is not None:
            _, by_solid, by_film = self._into_film(solid, film, self.conductance, self.cubic)
            whole = slope + by_film
            share, warmed, kept = by_solid / whole, gas_heat / whole, by_film / whole
        self._point = {'solid': np.array(solid), 'gas_ratio': self.gas_ratio, 'rate': rate, 'film': film,
                       'emitted': emitted, 'heat': heat, 'by_solid': emitted_slope * share,
                       'by_gas': emitted_slope * warmed, 'gas_heat': gas_heat * kept}
        return heat, slope * share

    # ---- the closed gas ----
    def inflows(self):
        """(parts, m) heat into the solid per area for 1 more of x of each part, at the last linearisation; None: x is
        given."""
        if self.gas == RESERVOIR or not self._point['rate'].any():                             # or nothing evaporates
            return None
        flows = np.zeros((self.count, len(self.part)))
        flows[self.part, np.arange(len(self.part))] = self._point['gas_heat']
        return flows

    def close(self, solid, responses) -> np.ndarray:
        """The changes of x since `linearise` with which no part gains helium, taken: the linearised law at T_s = solid
        + changes @ responses (parts, m), the temperatures 1 more of each x adds."""
        point, count = self._point, self.count

        def total(values):
            return np.bincount(self.part, self.areas * values, minlength=count)
        gained = total(point['emitted'] + point['by_solid'] * (solid - point['solid'])
                       - point['gas_ratio'][self.part] * point['rate'])
        matrix = np.column_stack([total(point['by_solid'] * response) for response in responses])
        matrix[np.diag_indices(count)] += total(point['by_gas'] - point['rate'])
        matrix[np.diag_indices(count)] += total(point['rate']) == 0.0                 # no gas over that part: x is kept
        before, change = point['gas_ratio'], np.linalg.solve(matrix, -gained)
        self.gas_ratio = np.maximum(before + change, _LEAST_GAS)                               # an iterate only
        return self.gas_ratio - before

    # ---- the solution ----
    def settle(self, solid) -> None:
        """The temperatures T_s [K] of the settled heat solution: J, q and T of the film; ValueError outside the
        superfluid."""
        rate, steepness = (values[self.part] for values in self._coefficients())
        coefficients = rate, steepness, self.gas_ratio[self.part]
        film = self._film_at(solid, self.conductance, self.cubic, *coefficients)
        lowest, highest = LOWEST * self.temperature, helium_data.T_MAX
        if not (film.min() >= lowest and film.max() <= highest):
            raise ValueError(f'{self.film.label}: with this heat the film would be between {film.min():.4g} and '
                             f'{film.max():.4g} K warm. Superfluid helium exists below {highest:g} K, and the law of '
                             f'the evaporation is used from {lowest:.3g} K on. Lower the heat, or give the solid a '
                             'better way to a cold place')
        emitted, _, self.heat, _ = self._exchange(film, *coefficients)
        self.evaporating, self.film_temperatures = emitted - self.gas_ratio[self.part] * rate, film
        self._flow = None

    def film_temperature(self, solid) -> np.ndarray:
        """T [K] of the film above T_s given per dof of its static space, with the present gas."""
        if self.conductance is None:
            return np.asarray(solid)
        space = self.film.static_space
        rate, steepness = (values[space.component_of_dof] for values in self._coefficients())
        cubic = None if self.cubic is None else space.nodal_average(self.cubic)
        return self._film_at(solid, space.nodal_average(self.conductance), cubic, rate, steepness,
                             self.gas_ratio[space.component_of_dof])

    def return_flow(self) -> np.ndarray:
        """(m, q, c) v_s [m/s] of the superflow that feeds the evaporation (header); a part that loses helium without a
        held edge gets the flow of J less its mean (report warns)."""
        from ...solvers.sparse_direct import factorize_host
        film, space = self.film, self.film.static_space
        profile = film.profile
        if self._flow is not None and self._flow[0] is profile:
            return self._flow[1]
        held = film._held_dofs(space)
        fed = self._fed(held)
        mean = np.where(fed, 0.0, self._net_loss() / self.part_areas)
        load = space.load(self.evaporating - mean[self.part])
        pinned = held.copy()
        first = np.unique(space.component_of_dof, return_index=True)[1]
        pinned[first[~fed]] = True                                                  # chi of a closed part: any constant
        thickness, fraction = film._local()
        stiffness = space.stiffness(film.helium.density * fraction * thickness)
        gathered = film.corner_helium()
        if gathered is not None:
            density = film.helium.density
            stiffness = (stiffness + gathered.terms(density, density * film.bulk_fraction, 0).flow).tocsr()
        chi = np.zeros(space.n_dofs)
        chi[~pinned] = factorize_host(stiffness[~pinned][:, ~pinned], real=True).solve_host(load[~pinned])
        velocity = space.gradients_at_quadrature(chi)
        self._flow = profile, velocity
        return velocity

    def _net_loss(self) -> np.ndarray:
        """(parts,) int J dA [kg/s]."""
        return np.bincount(self.part, self.areas * self.evaporating, minlength=self.count)

    def _fed(self, held) -> np.ndarray:
        """Bool per part: helium may come in through a held edge."""
        fed = np.zeros(self.count, dtype=bool)
        fed[self.film.static_space.component_of_dof[held]] = True
        return fed & (self.gas == RESERVOIR)

    def return_speeds(self) -> np.ndarray:
        """(m,) largest |v_s| [m/s] in every film element."""
        return np.sqrt((self.return_flow() ** 2).sum(axis=-1)).max(axis=1)

    def return_speed(self) -> float:
        """Largest |v_s| [m/s]."""
        return float(self.return_speeds().max())

    def is_whole(self) -> bool:
        """`return_flow` leaves out no net loss."""
        return not self._starved().any()

    def _starved(self) -> np.ndarray:
        """Bool per part: it loses or gains helium for good."""
        emitted = np.bincount(self.part, self.areas * np.abs(self.evaporating), minlength=self.count)
        return (~self._fed(self.film._held_dofs(self.film.static_space))
                & (np.abs(self._net_loss()) > _UNFED * emitted))

    def scalars(self) -> dict:
        """SCALARS of the drawn film; {} before a solution."""
        if self.evaporating is None:
            return {}
        warm = self.areas * np.maximum(self.heat, 0.0)
        return dict(zip(SCALARS, (float(self.areas @ self.heat), float(warm.sum()),
                                  float(self.areas @ np.maximum(self.evaporating, 0.0)),
                                  float(self.film_temperatures.max()), self.return_speed())))

    def report(self) -> None:
        """Run warnings of the film about the final state."""
        if self.evaporating is None:
            return
        self._check_temperatures()
        starved = self._starved()
        if self.gas == RESERVOIR and starved.any():
            self.film.warn_once('evaporation unfed', f'{int(starved.sum())} film part(s) lose or gain helium for good '
                                f'({float(np.abs(self._net_loss()[starved]).max()):.3g} kg/s): the gas is a reservoir '
                                'and no held_edge lets helium flow in, so this is no steady state. Take the closed '
                                'gas, or a held_edge where the film is fed; the return flow shown leaves the net loss '
                                'out')
        if self.critical_velocity is not None and self.return_speed() > self.critical_velocity:
            self.film.warn_once('evaporation speed', 'the superflow that feeds the warm place needs '
                                f'{self.return_speed():.3g} m/s, more than the critical velocity '
                                f'{self.critical_velocity:.3g} m/s: the film cannot supply it. The warm place dries '
                                'and gets warmer than computed here')

    def _check_temperatures(self) -> None:
        """Film and flow at another temperature than the one they are calculated for."""
        model, start = self.film.film_heat, self.temperature
        low, high = float(self.film_temperatures.min()), float(self.film_temperatures.max())
        if model.surface_temperature is not None:              # the waves: FilmHeatModel.rest_messages
            return model.check_fraction(self.film, self.film_temperatures)
        if max(high - start, start - low) > noticed_heating(start):
            self.film.warn_once('film temperature', (
                f'the heat physics makes the film {span(low, high)} K warm, but its thickness and '
                f'superfluid fraction are those at the setting, {start:.4g} K. The coupling '
                'heat_superfluid_temperature, added to this one, lets the film take its own temperature'))

    # ---- snapshots ----
    def solution_state(self) -> tuple:
        return self._potential, self.gas_ratio, self.evaporating, self.heat, self.film_temperatures

    def restore_solution(self, state) -> None:
        self._potential, self.gas_ratio, self.evaporating, self.heat, self.film_temperatures = state
        self._flow = None
