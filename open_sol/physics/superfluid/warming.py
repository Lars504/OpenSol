"""FilmWarming, a typed temperature of the superfluid film in a run in time (heat_signal): the thermomechanical
potential -int s dT that drives the film, and what such a run leaves out (the lower superfluid fraction; evaporation
without its feature). Host numpy."""
# The normal fluid is clamped, the superflow feels the chemical potential mu(h, T) alone: d mu = f d h - s dT (thermal
# header). The film gets the temperature T = T0 + sum of the typed changes theta(x, t), whatever the film does, so
#   rho phi_t = .. - rho V,   V(x, t) = -int_T0^T s dT' = -theta s_mean(T),   s_mean = mean entropy between T0 and T.
# V is one more potential of nonlinear.py, taken in the middle of a step: E1 - E0 = work - loss holds as for a pressure.
# A lasting theta in a film at rest: mu even gives f eta - (sigma / rho) lap eta = s theta, thicker where it is warm.
# Several features: the temperatures add up, not the potentials (s rises steeply).
# s_mean is tabulated against T, not V, so a tiny theta keeps all its digits.
#
# Left out, estimated by `judge` before the first step:
#   rho_s stays that at T0: m(h) belongs to the energy that the stepper keeps. The current through the warm place is too
#     large by rho_s(T0) / rho_s(T) - 1, the speed of waves there by half of it. The fountain force itself is exact.
#   Evaporation, unless evaporation.GasExchange computes it from the same T (Hertz-Knudsen as in thermal, accommodation
#   1, gas at rest at p0, T0, film of the thickness at rest):
#     J = p(T) / sqrt(2 pi R T) - p(T0) / sqrt(2 pi R T0),  p(T) = p_sat(T) exp(mu_0 / (R T)),
#     share lost = int J dt / (rho d) at the place that loses most, as if no helium flowed back. It takes (L - mu_0) J.
import math

import numpy as np

from . import helium_data
from .helium_data import SPECIFIC_GAS_CONSTANT
from .nonlinear import signal_step

NOTICED = 0.03                 # share of evaporated film, relative change of rho_s, above which a warning follows
_TABLE_POINTS = 4001           # of s_mean on each side of T0
_JUDGED_TIMES, _JUDGED_POINTS = 1000, 500       # at most, of the estimate


def _mean_entropy_table(start) -> tuple:
    """(T [K], s_mean [J/(kg K)]) of the header for T0 = start: trapezoids from T0 outwards, right to
    1e-5 where it matters (T > 0.1 K)."""
    sides = []
    for end in (0.0, helium_data.T_MAX):
        grid = np.linspace(start, end, _TABLE_POINTS)
        entropy = helium_data.entropy(np.clip(grid, 0.0, helium_data.T_MAX))
        means = np.cumsum(0.5 * (entropy[1:] + entropy[:-1])) / np.arange(1, _TABLE_POINTS)
        sides.append((grid[1:], means))
    (cold, below), (warm, above) = sides
    return (np.concatenate([cold[::-1], [start], warm]),
            np.concatenate([below[::-1], [float(helium_data.entropy(start))], above]))


def evaporation_rate(temperature, chemical_potential):
    """Mass [kg/(m^2 s)] that a film with mu_0 [m^2/s^2] emits at temperature [K] (header, without the gas)."""
    temperature = np.asarray(temperature, dtype=np.float64)
    thermal = SPECIFIC_GAS_CONSTANT * np.where(temperature > 0.0, temperature, 1.0)
    return (helium_data.vapour_pressure(temperature) * np.exp(chemical_potential / thermal)
            / np.sqrt(2.0 * math.pi * thermal))


def range_text(start, lowest, highest) -> str:
    """Why a film between these temperatures [K] cannot be computed; '' where it can."""
    if highest > helium_data.T_MAX:
        return (f'the film would reach {highest:.4g} K, but superfluid helium and its tables end at '
                f'{helium_data.T_MAX:g} K: use a temperature_change below {helium_data.T_MAX - start:.4g} K')
    if lowest < start and not lowest > 0.0:
        return (f'the film would cool from {start:.4g} K to {lowest:.4g} K: the negative part of the signal must stay '
                f'above -{start:.4g} K. Use a smaller temperature_change, or a gaussian_pulse, which has no negative part')
    return ''


def fraction_text(start, lowest, highest) -> str:
    """What the constant superfluid fraction costs between two temperatures [K]; '' below NOTICED."""
    def ratio(temperature):
        return helium_data.superfluid_fraction(start) / helium_data.superfluid_fraction(temperature)
    furthest = max((lowest, highest), key=lambda temperature: abs(ratio(temperature) - 1.0))
    error = float(ratio(furthest)) - 1.0
    if not abs(error) > NOTICED:
        return ''
    grid = np.linspace(start, furthest, 201)
    kept = grid[np.abs(ratio(grid) - 1.0) <= NOTICED][-1]
    warm, much, fast = ('warm', 'much', 'fast') if error > 0.0 else ('cold', 'little', 'slow')
    return (f'the film gets as {warm} as {furthest:.4g} K, but the run keeps the superfluid fraction of {start:.4g} K. That '
            f'lets {abs(error):.0%} too {much} helium flow through the {warm} place and makes waves there about '
            f'{abs(math.sqrt(1.0 + error) - 1.0):.0%} too {fast}. As far as {kept:.4g} K the first error stays below '
            f'{NOTICED:.0%}')


def evaporation_text(share, highest, heat) -> str:
    """What evaporates at the warmest place, as a share of the film, with the heat [W/m^2] it takes; '' below NOTICED."""
    if not share > NOTICED:
        return ''
    lost = 'all of its helium' if share >= 1.0 else f'about {share:.0%} of its helium'
    return (f'at up to {highest:.4g} K the warmest place of the film would lose {lost} by evaporation during the signal '
            'if none flowed back, but the run keeps it all, so the film comes out too thick there. Add an evaporation '
            'feature: it computes this. A shorter or smaller signal or a colder film loses less. Evaporation alone takes '
            f'up to {heat:.2g} W/m^2 there, which the source must bring')


def losses(start, times, temperatures, chemical_potential, mass, spare=1.0) -> tuple:
    """(largest share of the film that is gone at any time, largest heat [W/m^2] that takes) for temperatures (times,
    places) [K], mu_0 (places) and film masses [kg/m^2]; spare: the times cover 1 / spare of a signal that goes on
    evenly."""
    flux = evaporation_rate(temperatures, chemical_potential) - evaporation_rate(start, chemical_potential)
    gone = np.concatenate([np.zeros((1, flux.shape[1])),
                           np.cumsum(0.5 * (flux[1:] + flux[:-1]) * np.diff(times)[:, None], axis=0)]) / mass
    place = np.unravel_index(int(flux.argmax()), flux.shape)
    heat = float(helium_data.latent_heat(temperatures[place]) - chemical_potential[place[1]]) * float(flux[place])
    return max(float(np.abs(gone).max()), spare * float(np.abs(gone[-1]).max())), max(heat, 0.0)


def _span(signal) -> tuple:
    """(first, last) time [s] at which a signal is above 1e-6 of its peak."""
    half = {'gaussian_pulse': lambda: 3.8 * signal.width, 'ricker': lambda: 1.5 / signal.frequency}.get(signal.kind)
    if half is not None:
        return signal.delay - half(), signal.delay + half()
    return 0.0, math.inf if signal.kind == 'sine' else signal.cycles / signal.frequency


def judged_times(signals, duration) -> tuple:
    """(times [s] that resolve all signals while they act in a run, `spare` of losses)."""
    spans, step, spare = [_span(signal) for signal in signals], min(map(signal_step, signals)), 1.0
    first = min(max(0.0, min(begin for begin, _ in spans)), duration)
    last = min(duration, max(stop for _, stop in spans))
    if any(math.isinf(stop) for _, stop in spans) and last - first > step * _JUDGED_TIMES:           # a sine: its start
        spare = (last - first) / (step * _JUDGED_TIMES)
        last = first + step * _JUDGED_TIMES
    count = min(max(math.ceil((last - first) / step), 1), _JUDGED_TIMES)
    return np.linspace(first, last, count + 1), spare


def verdict(start, times, theta, mass, chemical_potential, spare=1.0) -> tuple:
    """(why the film cannot be computed or '', [(key, warning)]) for typed changes theta (times, places) [K]; the rest
    as in losses, mass None: unknown, or evaporation is computed."""
    temperatures = start + theta
    lowest, highest = min(float(temperatures.min()), start), max(float(temperatures.max()), start)
    refused = range_text(start, lowest, highest)
    if refused:
        return refused, []
    notes = [('warm film', fraction_text(start, lowest, highest))]
    if mass is not None:
        share, heat = losses(start, times, temperatures, chemical_potential, mass, spare)
        notes.append(('evaporating film', evaporation_text(share, highest, heat)))
    return '', [note for note in notes if note[1]]


def expected_verdict(start, changes, signal, duration, expected, density) -> tuple:
    """`verdict` before a run for some typed changes [K] at signal 1; expected: (thickness [m], law) of the film or None."""
    times, spare = judged_times([signal], duration)
    theta = np.asarray(signal.value(times))[:, None] * np.asarray(changes, dtype=np.float64)
    if expected is None:
        return verdict(start, times, theta, None, None)
    thickness, law = expected
    potential = np.full(theta.shape[1], float(law.chemical_potential(thickness)))
    return verdict(start, times, theta, density * thickness, potential, spare)


class FilmWarming:
    """The temperature that all heat_signals of one film give it: one drive of the time stepper. temperature: T0 [K];
    duration [s] of the run, for `judge`."""

    def __init__(self, temperature, duration):
        self.temperature, self.duration = float(temperature), float(duration)
        self.changes = {}                      # feature name -> nonlinear.SignalPattern of theta [K]
        self.evaporates = False                # set by evaporation.GasExchange: the run computes what evaporates
        self.present = self.temperature, 0.0   # (T, V) of the last call, numbers or (m, q)
        self._table = self._judged = None

    def add(self, name, pattern) -> None:
        if name in self.changes:
            raise ValueError(f"'{name}' is registered twice")
        self.changes[name] = pattern

    def __call__(self, solver, space, time):
        """V [m^2/s^2] at the quadrature points: a drive of FilmTimeStepper.add_drive."""
        if self._judged is not space:
            self.judge(solver, space)
            self._judged = space
        parts = [part for part in (change(solver, space, time) for change in self.changes.values()) if part is not None]
        if not parts:
            self.present = self.temperature, 0.0
            return None
        change = sum(parts)
        temperature = self.temperature + change
        self._refuse(solver, range_text(self.temperature, float(temperature.min()), float(temperature.max())))
        self.present = temperature, -change * np.interp(temperature, *self._table)
        return self.present[1]

    @property
    def names(self) -> str:
        return ' and '.join(map(repr, self.changes))

    def _refuse(self, solver, text) -> None:
        if text:
            raise ValueError(f'{solver.label}: {self.names}: {text}')

    def judge(self, solver, space) -> None:
        """Refuse temperatures outside of the superfluid, warn of what is left out (module header)."""
        self._table = _mean_entropy_table(self.temperature)
        changes = list(self.changes.values())
        times, spare = judged_times([change.signal for change in changes], self.duration)
        places = [change.extremes(solver, space) for change in changes if change.still]
        if len(changes) > 1 or not places:     # the largest sum may lie anywhere
            places.append(np.arange(0, space.weights.size, max(1, space.weights.size // _JUDGED_POINTS)))
        places = np.unique(np.concatenate(places))
        theta = np.zeros((len(times), len(places)))
        for change in changes:
            theta += change.at_places(solver, space, times, places)
        element = places // space.weights.shape[1]
        mass = None if self.evaporates else (solver.helium.density
                                             * space.values_at_quadrature(solver.profile.thickness).ravel()[places])
        potential = solver.profile.chemical_potential[space.component_of_element[element]]
        refused, notes = verdict(self.temperature, times, theta, mass, potential, spare)
        self._refuse(solver, refused)
        for key, text in notes:
            solver.warn_once(key, f'{self.names}: {text}')
