"""The temperature of a superfluid film in a run in time: typed (TypedHeat) or solved from absorbed power (SolvedHeat),
with evaporation and the superfluid fraction that follow it; a quick look at a pulse before the run. Host numpy, scipy
inside functions."""
# Solved temperature. Third unknown of nonlinear.py: theta = T - T0 at every quadrature point, because heat does not flow
# along the film (about 1 um in 1 us, estimate) and the superflow carries no entropy. Per area
#   S = rho h s(T) + S_s(T),   T S_t = q - q_s(T) - q_e(T, mu')
# S_s: entropy of the surface (T dS_s/dT = helium_data.surface_heat_capacity, most of the total below 0.7 K in 10 nm, does
# not depend on h), q absorbed power, q_e, J: evaporation.GasExchange, q_s = G (T^4 - T0^4) / (4 T0^3) into a solid that
# stays at T0 (phonon radiation; G: its slope at T0).
#
# One step a from (h0, theta0) to (h1, theta1). A(theta) = int_0^theta t s'(t) dt, the same for S_s: the heat above T0 is
# E_h = rho h A + A_s + T0 (S - S(T0, h)). Bars: means of both ends, D: differences,
#   Th = (rho hbar DA + DA_s) / (rho hbar Ds + DS_s)                       the temperature change of the step
#   (T0 + Th) DS = a (q - q_s(Th) - q_e(Th, mu'))                          one scalar equation per point
#   V_T = Abar - Th sbar                                                   in the place of -int s dT (its value for DT -> 0)
# Then D(rho h A + A_s) = rho V_T Dh + Th DS exactly, for any step length and any table of s: V_T works like a drive (the
# ledgers of nonlinear.py hold as they are), what it gives to the flow is missing in the heat, and every channel makes
# entropy: heat goes over at the one temperature T0 + Th. q is the MEAN over the step: a pulse shorter than a step
# keeps its energy. theta1 is eliminated inside every Newton iterate, so exchange within ns needs no short steps.
#
# A wall that stretches (wall_in_time.py) takes up sigma = a b [kg/m^2] in the step, b = the rate at which it needs
# helium to stay covered at one thickness. The normal fluid goes with the wall, so this helium comes without entropy
# too and sigma sbar joins DS (`stretched`). The heat in the grown area gains sigma (Abar + T0 sbar), which leaves V_T
# (rho Dh + sigma) + a (q - q_s - q_e): V_T works on all helium that comes, on the part sigma as a force -V_T on the
# wall. The growth of the surface with its S_s is left out, as in thermal.py.
#
# Superfluid fraction. rho_s(T) / rho_s(T0) of the bulk multiplies the mobile mass m(h) (`share`), typed: at the
# temperature of the middle of a step, solved: at that of its start, constant within the step. Between steps the energy
# m |v0 + grad phi|^2 / 2 jumps: superfluid that turned normal stands still, its kinetic energy is heat (`converted`).
import math
from dataclasses import dataclass

import numpy as np

from . import helium_data
from .laws import atomic_layers

_GRID = 1e-3                   # [K] of the tables; capacities linear in between: right to 1e-6 above 0.3 K
_SPARE = 1.0                   # [K] tabulated above T_MAX, with the capacities of T_MAX: iterates only
_COLDEST = 1e-3                # x T0: iterates stay above
_SETTLED = 1e-7                # a correction of theta this small (relative) is the last one: Newton squares it
_SAME = 1e-6                   # x theta: a change below it takes the limits of the divided differences
_NOTHING = 1e-20               # [K]
_ROUNDS = 60


class Entropies:
    """Per T0 = start [K]: s - s(T0), A, s' of the liquid (per kg) and of the surface (per m^2) against theta. Exact
    integrals of capacities that are linear between grid points counted from T0, so small theta keep their digits."""

    def __init__(self, start):
        self.start, self.entropy = float(start), float(helium_data.entropy(start))
        self.below = math.ceil(start / _GRID)
        count = self.below + math.ceil((helium_data.T_MAX + _SPARE - start) / _GRID) + 1
        nodes = _GRID * (np.arange(count) - self.below)
        warm = np.clip(start + nodes, 1e-4, helium_data.T_MAX)
        slopes = helium_data.specific_heat(warm) / warm, helium_data.surface_heat_capacity(warm) / warm
        self._tables = []                                              # (s', its slope in the cell above, s, A)
        for slope in slopes:
            rise = np.diff(slope) / _GRID
            parts = [0.5 * _GRID * (slope[1:] + slope[:-1])]                                    # of every cell: s, A
            parts.append(nodes[:-1] * parts[0] + _GRID ** 2 * (slope[:-1] / 2.0 + rise * _GRID / 3.0))
            sums = []
            for part in parts:
                total = np.zeros(count)
                total[self.below + 1:] = np.cumsum(part[self.below:])
                total[:self.below] = -np.cumsum(part[:self.below][::-1])[::-1]
                sums.append(total)
            self._tables.append((slope, np.concatenate([rise, rise[-1:]]), *sums))

    def __call__(self, theta) -> tuple:
        """(s - s(T0), A, s') of the liquid, then of the surface."""
        node = np.trunc(theta / _GRID).astype(np.int64)                        # the grid point on the side of T0
        nodes, place = _GRID * node, node + self.below
        rest, cell, found = theta - nodes, place - (theta < 0.0), []
        for slopes, rises, entropies, heats in self._tables:
            slope, more = slopes.take(place), rises.take(cell) * rest
            gained = rest * (slope + 0.5 * more)
            found += [entropies.take(place) + gained,
                      heats.take(place) + nodes * gained + rest * rest * (slope / 2.0 + more / 3.0), slope + more]
        return tuple(found)


class SuperfluidShare:
    """rho_s(T) / rho_s(T0) of bulk helium."""

    def __init__(self, start):
        self._grid = np.linspace(0.0, helium_data.T_MAX, 4001)
        self._ratio = helium_data.superfluid_fraction(self._grid) / float(helium_data.superfluid_fraction(start))
        self.start = start

    def __call__(self, theta):
        """At T0 + theta, clipped to the superfluid; None where nothing changed yet."""
        return np.interp(self.start + theta, self._grid, self._ratio) if np.any(theta) else None


@dataclass(eq=False)
class Reaction:
    """What the heat does to an iterate, at the quadrature points: flux J [kg/(m^2 s)], push V_T [m^2/s^2] that the drives
    lack, with their derivatives by h1 and mu'; None: none."""
    flux: object = None
    flux_by_height: object = None
    flux_by_potential: object = None
    push: object = None
    push_by_height: object = None
    push_by_potential: object = None
    flux_by_stretch: object = None                        # by sigma of the header
    push_by_stretch: object = None


class TypedHeat:
    """The heat side of a run whose temperature a warming.FilmWarming types: that is the drive, here are the evaporation
    (gas: evaporation.GasExchange or None) and the superfluid share."""
    absorbed = to_solid = stored = turned_over = from_vortices = 0.0
    solved = False
    stretched = None                                      # [kg/m^2] as in SolvedHeat: a typed temperature needs none

    def __init__(self, warming, gas):
        self.warming, self.gas, self.start = warming, gas, warming.temperature
        self._share = SuperfluidShare(warming.temperature)

    @property
    def names(self) -> str:
        return self.warming.names

    def prepare(self, time, span):
        """The share of a step, once the drives were asked for it."""
        self._theta, self.fountain = self.warming.present
        return self._share(self._theta)

    def begin(self, thickness, converted) -> None:
        """Nothing here depends on the film."""

    def react(self, thickness, change) -> Reaction:
        if self.gas is None:
            return Reaction()
        flux, _, slope = self.gas.exchange(self._theta, change)[:3]
        return Reaction(flux=flux, flux_by_potential=slope)

    def book(self, reaction, thickness, change, weights) -> float:
        """Take the step; the heat [J] that evaporation took."""
        return 0.0 if self.gas is None else float((weights * self.gas.exchange(self._theta, change)[3]).sum())

    def change(self, solver, space, time) -> np.ndarray:
        """theta [K] at the quadrature points at a time."""
        return np.broadcast_to(self.warming.change(solver, space, time), space.weights.shape)

    def state(self):
        return None

    def restore(self, state) -> None:
        """See state."""


class SolvedHeat:
    """The film temperature solved from absorbed power (header). power: warming.FilmPower; gas: evaporation.GasExchange
    or None; conductance (m, 1) or 0: G [W/(m^2 K)]."""
    fountain = 0.0                                        # none of the drives is its V_T
    solved = True
    stretched = None                                      # (m, q) sigma [kg/m^2] of the header, None: the wall is still

    def __init__(self, solver, space, power, gas, conductance):
        self.solver, self.space, self.power, self.gas, self.conductance = solver, space, power, gas, conductance
        self.start, self.density = power.temperature, solver.helium.density
        self._entropies, self._share = Entropies(self.start), SuperfluidShare(self.start)
        self._least = -(1.0 - _COLDEST) * self.start
        self._most = helium_data.T_MAX + 0.5 * _SPARE - self.start
        self.absorbed = self.to_solid = self.stored = 0.0                                       # [J] since the start
        self.waiting, self.from_vortices = 0.0, 0.0        # friction heat: (m, 1) [J/m^2] of the next step, [J] so far
        self.turned_over = 0.0                 # [J] sum of what every place took and gave: scale of the heat balance
        self._take(np.zeros(space.weights.shape))
        self._rates = []

    @property
    def names(self) -> str:
        return self.power.names

    @property
    def remedy(self) -> str:
        return f'Lower absorbed_power, stretch the pulse or widen the spot. {OF_THE_FILM}'

    def _take(self, theta) -> None:
        self._theta, self._now = theta, self._entropies(theta)

    # ---- one step ----
    def prepare(self, time, span):
        """The share of a step and its mean power."""
        self._time, self._span = time, span
        self._power = self.power.mean(self.solver, self.space, time, span)
        return self._share(self._theta)

    def begin(self, thickness, converted) -> None:
        """thickness (m, q) at the start; converted [J/m^2]: kinetic energy that the change of the share set free."""
        self._height, self._heat = thickness, self._power if converted is None else self._power + converted / self._span
        if np.ndim(self.waiting):
            self._heat = self._heat + self.waiting / self._span
        self._guess = self._theta
        if self._rates:
            self._guess = np.clip(self._theta + self._span * self._rates[-1], self._least, self._most)

    def _balance(self, theta, thickness, change) -> dict:
        """The scalar equation (header) at theta1, its terms and derivatives."""
        (s0, a0, _, o0, b0, _), (s1, a1, c1, o1, b1, d1) = self._now, self._entropies(theta)
        density, middle = self.density, 0.5 * (self._height + thickness)
        mass, ds, da = density * middle, s1 - s0, a1 - a0
        rise = mass * ds + (o1 - o0)
        same = np.abs(theta - self._theta) <= _SAME * (np.abs(theta) + np.abs(self._theta)) + _NOTHING
        safe = np.where(same, 1.0, rise)
        mean = np.where(same, 0.5 * (theta + self._theta), (mass * da + (b1 - b0)) / safe)       # Th
        mean_slope = np.where(same, 0.5, (theta - mean) * (mass * c1 + d1) / safe)
        mean_by_height = np.where(same, 0.0, 0.5 * density * (da - mean * ds) / safe)
        entropy = self._entropies.entropy + 0.5 * (s0 + s1)                                                       # sbar
        gained = density * entropy * (thickness - self._height) + rise                                            # DS
        capacity = density * thickness * c1 + d1
        if self.stretched is not None:
            gained, capacity = gained + self.stretched * entropy, capacity + 0.5 * self.stretched * c1
        warm = self.start + mean
        loss, loss_slope = self._loss(mean)
        flux = flux_by_potential = flux_slope = loss_by_potential = taken = 0.0
        if self.gas is not None:
            flux, flux_slope, flux_by_potential, taken, slope, loss_by_potential = self.gas.exchange(mean, change)
            loss_slope = loss_slope + slope
        by_mean = gained + self._span * loss_slope
        return {'theta': theta, 'gained': gained, 'values': (s1, a1, c1, o1, b1, d1), 'mean': mean,
                'loss': loss, 'taken': taken, 'flux': flux, 'flux_slope': flux_slope, 'flux_by_potential': flux_by_potential,
                'miss': warm * gained - self._span * (self._heat - loss - taken),
                'slope': warm * capacity + by_mean * mean_slope, 'warm': warm,
                'by_height': warm * density * (self._entropies.entropy + s1) + by_mean * mean_by_height,
                'by_potential': self._span * loss_by_potential, 'mean_slope': mean_slope,
                'mean_by_height': mean_by_height, 'entropy': entropy, 'heat': 0.5 * (a0 + a1), 'capacity': c1}

    def _loss(self, mean) -> tuple:
        """(q_s, its slope by Th) into the solid at the temperature change Th of the step."""
        warm = self.start + mean
        loss = self.conductance * mean * (warm + self.start) * (warm ** 2 + self.start ** 2) / (4.0 * self.start ** 3)
        return loss, self.conductance * (warm / self.start) ** 3

    def _settle(self, thickness, change) -> tuple:
        """(theta1, its `_balance`) for a thickness (m, q) at the end and mu' of the step."""
        theta = self._guess
        for _ in range(_ROUNDS):
            with np.errstate(over='ignore', invalid='ignore'):                    # a wild iterate: told below
                point = self._balance(theta, thickness, change)
                step = point['miss'] / point['slope']
            size, scale = float(np.abs(step).max()), float(np.abs(theta).max())
            if not math.isfinite(size) or size <= 1e-13 * scale + _NOTHING:
                break
            theta = np.clip(theta - step, self._least, self._most)
            if size <= _SETTLED * scale + _NOTHING:
                point = self._balance(theta, thickness, change)
                break
        else:
            size = math.inf
        if not math.isfinite(size):
            raise RuntimeError('the temperature of the film does not converge')
        return theta, point

    def react(self, thickness, change) -> Reaction:
        """The step for a thickness (m, q) at the end and mu', theta1 solved for."""
        theta, point = self._settle(thickness, change)
        self._guess, self._point = theta, point
        by_height, by_potential = -point['by_height'] / point['slope'], -point['by_potential'] / point['slope']  # of theta1
        slope = 0.5 * (theta - point['mean']) * point['capacity'] - point['mean_slope'] * point['entropy']
        reaction = Reaction(push=point['heat'] - point['mean'] * point['entropy'],
                            push_by_height=slope * by_height - point['mean_by_height'] * point['entropy'],
                            push_by_potential=slope * by_potential)
        if self.gas is not None:
            reaction.flux = point['flux']
            reaction.flux_by_height = point['flux_slope'] * (point['mean_slope'] * by_height + point['mean_by_height'])
            reaction.flux_by_potential = point['flux_by_potential'] + point['flux_slope'] * point['mean_slope'] * by_potential
        if self.stretched is not None:
            by_stretch = -point['warm'] * point['entropy'] / point['slope']
            reaction.push_by_stretch = slope * by_stretch
            if self.gas is not None:
                reaction.flux_by_stretch = point['flux_slope'] * point['mean_slope'] * by_stretch
        return reaction

    def book(self, reaction, thickness, change, weights) -> float:
        """Take the step of the last `react`; the heat [J] that evaporation took. weights: dA x span."""
        point, theta = self._point, self._point['theta']
        warmest = float(theta.max())
        if self.start + warmest > helium_data.T_MAX:
            place = np.unravel_index(int(theta.argmax()), theta.shape)
            where = ', '.join(f'{value:.4g}' for value in self.space.points[place])
            kept = '' if self.gas is not None or np.any(self.conductance) else (
                ' Without an evaporation or substrate_conductance feature the film keeps all heat: add them.')
            raise ValueError(f'{self.solver.label}: {self.names}: the film gets warmer than {helium_data.T_MAX:g} K near '
                             f'({where}) m at t = {self._time + self._span:.4g} s, there it is no superfluid any more. '
                             f'{self.remedy}.{kept}')
        before = self._warmth(self._height, self._now)
        self._rates = [(theta - self._theta) / self._span]
        self._theta, self._now = theta, point['values']
        areas = weights / self._span
        gained = self._warmth(thickness, self._now) - before + self.start * point['gained']
        gained = areas * (gained if self.stretched is None else gained + self.stretched * point['heat'])
        self.stored += float(gained.sum())
        self.turned_over += float(np.abs(gained).sum() + (weights * (np.abs(self._power) + np.abs(point['loss'])
                                                                     + np.abs(point['taken']))).sum())
        self.absorbed += float((weights * self._power).sum())
        if np.ndim(self.waiting):
            self.from_vortices += float((weights / self._span * self.waiting).sum())
            self.waiting = 0.0
        self.to_solid += float((weights * point['loss']).sum())
        return float((weights * point['taken']).sum())

    def _warmth(self, thickness, values) -> np.ndarray:
        """rho h A + A_s [J/m^2] of the header; with T0 S, whose change `_balance` has with all digits, the heat stored."""
        return self.density * thickness * values[1] + values[4]

    # ---- what others read ----
    def change(self, solver, space, time) -> np.ndarray:
        """theta [K] at the quadrature points now."""
        return self._theta

    def conservation_records(self) -> list:
        """Balances beside film_heat_balance."""
        return []

    def state(self):
        return (self._theta, self.absorbed, self.to_solid, self.stored, self.turned_over, list(self._rates),
                self.waiting, self.from_vortices)

    def restore(self, state) -> None:
        (theta, self.absorbed, self.to_solid, self.stored, self.turned_over, rates, self.waiting,
         self.from_vortices) = state
        self._take(theta)
        self._rates = list(rates)


# ---- before a run ----
OF_THE_FILM = ('absorbed_power is what ends up in the film: of a light pulse nearly all goes into the solid, or through it')


def expected_pulse(start, times, power, thickness, law, density, vapour, conductance, layers) -> dict:
    """What a pulse does to a spot no helium flows to: power [W/m^2] at times [s]; vapour as in evaporation.gas_law or
    None, conductance [W/(m^2 K)]. {'energy' [J/m^2], 'warmest' [K], 'left' share of the film, 'ends': '' | 'warm' | 'dry'
    (fewer than `layers` atomic layers), 'time' of that}."""
    from scipy.integrate import solve_ivp
    from .evaporation import GasExchange
    table, rest = Entropies(start), float(np.ravel(law.chemical_potential(thickness))[0])
    gas = None if vapour is None else GasExchange(np.zeros(1, dtype=np.int64), np.array([rest]), vapour, start)
    least = max(layers / float(atomic_layers(1.0, density)), 0.02 * thickness)

    def rates(time, state):
        theta, height = float(np.clip(state[0], -0.99 * start, helium_data.T_MAX - start + 0.1)), max(state[1], 0.5 * least)
        s, a, capacity, _, _, surface = (float(value) for value in table(np.float64(theta)))
        warm, entropy = start + theta, table.entropy + s
        heat = float(np.interp(time, times, power)) - conductance * (warm ** 4 - start ** 4) / (4.0 * start ** 3)
        flux = 0.0
        if gas is not None:
            change = float(np.ravel(law.chemical_potential(height))[0]) - rest + a - theta * entropy
            found = gas.exchange(theta, np.array([[change]]))
            flux, heat = float(found[0][0, 0]), heat - float(found[3][0, 0])
        return [(heat / warm + entropy * flux) / (density * height * capacity + surface), -flux / density]

    def warm(time, state):
        return start + state[0] - helium_data.T_MAX

    def dry(time, state):
        return state[1] - least
    warm.terminal = dry.terminal = True
    found = solve_ivp(rates, (times[0], times[-1]), [0.0, thickness], method='LSODA', rtol=1e-5, atol=[1e-8, 1e-15],
                      events=(warm, dry), max_step=max((times[-1] - times[0]) / 50.0, 4.0 * (times[1] - times[0])))
    ends = 'warm' if len(found.t_events[0]) else 'dry' if len(found.t_events[1]) else ''
    return {'energy': float(np.trapezoid(power, times)), 'warmest': start + float(found.y[0].max()),
            'coldest': start + float(found.y[0].min()), 'left': float(found.y[1].min()) / thickness, 'ends': ends,
            'time': float(found.t[-1])}
