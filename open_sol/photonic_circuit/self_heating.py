"""Rings of a photonic circuit that the light they absorb warms: the steady temperatures they can have in the light of a
run, which of them are stable, and the one the run takes.

Balance. A ring of the value absorbed_share s loses the mean power L (light in minus light out, all ports), of which
    h = s L(T)
becomes heat in it, beside that of its heater; the rest is scattered. The thermal network (temperature) turns the heats
into temperatures, these move the resonances, and with them L: the temperatures are a fixed point. L is the mean over
the whole pattern of a link, because heat needs microseconds and a bit picoseconds. A pattern that lasts as long as the
heat needs would be followed (validation warns from 1 us on). Alone on a guide, in steady light, with d the distance of
light and cold resonance and p = R |df/dT| h the warming in half linewidths,
    p = a / (1 + (d - p)^2):
one state below a = 8 / (3 sqrt 3) and for d < sqrt 3, three in a range of d above, the middle one unstable. There the
state depends on the past: the setting thermal_start.

One such ring: all states. The balance is followed over the heat from 0 to s x (all light that enters the circuit). L as
a function of the ring's detuning is a sum of Lorentz curves no narrower than its own loss makes them, whatever
surrounds it (light that comes back can undo the loss to the guides at most), and a Lorentz curve of half width w grows
or falls by exp(2 asinh(x / 2 w)) at most within x. Each step goes as far as no state can lie in between, and small
ones close to a state; where the balance nearly touches 0 its extremum is searched. The steps are exact for steady
light; a modulated ring has a mean over such curves, smoothed by its photon lifetime. Changes of other parts that the
ring warms are limited per step instead. A state is stable where the absorbed heat rises less with the temperature than
the heat that flows off.

Several rings: no search finds all states for sure. From cold rings and from rings much hotter than any light makes
them the temperatures are followed to their end, as if all rings had the same thermal time constant (implicit steps).
Where the two ends differ both are reported. Others may exist, such as one ring hot and its neighbour cold.

Cost and error. Each trial temperature takes the real circuit: of a spectrum one solve at the frequencies of the lasers,
of a link the whole solve, reflections and photon lifetimes included, but with the shortest pattern (127 symbols,
milliseconds). Only the last runs take the whole pattern: their absorbed light corrects the state with the slope of the
search until both agree (_AGREED). SelfHeating.scan_error is what the short pattern was off; states not used keep it.

Not included: loss that grows with the light (two photons, free carriers) and the heat of light lost outside rings. Of a
driven ring modulator only one resonance exists in the model, hence no state near the next one."""
import math
from dataclasses import replace

import numpy as np

from ..core.model_check import WARNING
from .components import COMPONENT_TYPES, HOT
from .parts import own_half_width, ring_half_width
from .temperature import HeatedState, SelfHeating, apply_state, self_heated
from .validation import CircuitError, build_parts

_AGREED = 1e-7                           # relative difference between the heat of a run and the absorbed light in it
_MOST_RUNS = 12                          # of the whole pattern, to correct the state found with the short one
_MOST_TRIALS = 20_000
_LEAST_STEP = 0.05                       # half widths: steps of the search close to a state
_LARGEST_TURN = 0.2                      # rad: phase of another part that a step may change
_NARROWEST = 1e-3                        # of the half width of a ring: least part its own loss is taken to have
_SLOPE_STEP = 1e-3                       # half widths: difference quotients
_MOST_LISTED = 5                         # states in a warning

_LOST_STATE = ('the temperature of the rings that light warms did not settle with the whole pattern: it lies close to '
               "the edge where a state ends. Move the wavelength a little, or try the other 'thermal_start'")


class _EndOfRange(Exception):
    """A trial temperature at which a component cannot be."""


def entering_power(checked, powers=None) -> float:
    """Most power [W] the circuit can take from its lasers (powers {laser: W}, default: their settings): a face of
    reflectance R lets a steady wave of power P feed P / (1 - R) into a resonance at most."""
    lights = checked.of_kind('light')
    return sum((light.power if powers is None else powers[name]) / (1.0 - checked.operating[name]['reflectance'])
               for name, light in lights.items())


def settle(checked, entering, scan, run=None):
    """Find the state of the rings that light warms and bring `checked` (operating, parts, temperature, issues) to it.
    entering: of entering_power. scan(checked, rings) -> ({ring: mean power it loses [W]}, anything) solves the circuit
    for a trial temperature; run: the same for the whole run, default scan. Returns the second result of the last run.
    CircuitError where there is none."""
    balance = _Balance(checked, entering, scan)
    found, complete = (balance.all_states(), True) if len(balance.rings) == 1 else (balance.followed(), False)
    stable = [place for place, (_, slopes) in enumerate(found) if _is_stable(slopes)]
    if not stable:
        balance.fail('no stable temperature was found for the rings that light warms')
    chosen = stable[-1 if checked.settings['thermal_start'] == HOT else 0]
    heats, slopes = found[chosen]
    for attempt in range(_MOST_RUNS):
        trial = balance.variant(heats, strict=True)
        absorbed, result = balance.absorbed_in(trial, run or scan)
        rest = absorbed - heats
        largest = float(np.max(np.maximum(absorbed, heats)))
        if attempt == 0:
            error = float(np.max(np.abs(rest))) / largest if largest > 0.0 else 0.0
        if np.argmin([np.max(np.abs(heats - heat)) for heat, _ in found]) != chosen:
            balance.fail(_LOST_STATE)                      # the correction has left for another state
        if np.max(np.abs(rest)) <= _AGREED * largest:
            break
        heats = np.clip(heats + np.linalg.solve(np.eye(heats.size) - slopes, rest), 0.0, balance.most)
    else:
        balance.fail(_LOST_STATE)
    states = []
    for place, (heat, slopes) in enumerate(found):
        used = place == chosen
        state = balance.network.state(absorbed=balance.named(heats if used else heat))
        temperatures = dict(zip(balance.network.names, state.temperature[0].tolist()))
        states.append(HeatedState({name: temperatures[name] for name in balance.rings},
                                  balance.named(heats if used else heat), _is_stable(slopes), used))
    report = SelfHeating(states, complete, balance.trials, error)
    known = {(issue.path, issue.message) for issue in checked.issues}
    checked.issues.extend(issue for issue in trial.issues if (issue.path, issue.message) not in known)
    checked.operating, checked.parts = trial.operating, trial.parts
    checked.temperature = replace(trial.temperature, self_heating=report)
    for name, most in zip(balance.rings, balance.most):
        turn = checked.temperature.parts[name].two_pi_power
        if name in checked.drives and turn is not None and most > 0.5 * turn:
            checked.add('info', ('instances', name, 'absorbed_share'), 'this light could push the ring to its next '
                        'resonance, which the model of a driven ring does not have: states there were not looked for')
    if len(stable) > 1:
        _report_several(checked, balance.rings, report)
    return result


def _is_stable(slopes) -> bool:
    return bool(np.max(np.linalg.eigvals(slopes).real) < 1.0)


def _report_several(checked, rings, report):
    def text(state):
        places = ', '.join(f'{name} {state.temperature[name]:.2f} K' for name in rings)
        return f"{places} ({'used' if state.used else 'stable' if state.stable else 'unstable'})"
    start = checked.settings['thermal_start']
    listed = [state for place, state in enumerate(report.states) if place < _MOST_LISTED or state.used]
    checked.add('warning', ('analysis', 'common', 'thermal_start'),
                f"light warms {', '.join(rings)}, and more than one steady temperature is possible in the same light: "
                + '; '.join(text(state) for state in listed)
                + (f'; and {len(report.states) - len(listed)} more' if len(listed) < len(report.states) else '')
                + f'. This run starts {start}; which one a chip takes depends on how the light and the heaters came to '
                  'their values' + ('' if report.complete else '. There may be further states, with some rings hot and '
                                                               'others cold'))


class _Balance:
    """The heats h (rings,) [W] absorbed light gives the rings against the light they absorb at h."""

    def __init__(self, checked, entering, scan):
        self.checked, self.scan, self.trials = checked, scan, 0
        self.network, self.rings = checked.network, self_heated(checked)
        self.share = np.array([checked.values[name]['absorbed_share'] for name in self.rings])
        self.most = self.share * entering * (1.0 + 1e-6)                     # no state lies above
        names = list(self.network.names)
        places = [names.index(name) for name in self.rings]
        warming = self.network.between[:, places].copy()                     # [K/W] of every part by every ring
        for column, name in enumerate(self.rings):
            warming[places[column], column] = checked.values[name]['thermal_resistance']
        self.moving = [name for name, row in zip(names, warming) if name in self.network.responding and np.any(row)]
        self.width, self.cap = self._scales(names, warming)

    def _scales(self, names, warming) -> tuple:
        """(half width of each ring's resonance, for its own loss alone; largest step that hardly changes the other
        parts), (rings,) each, as own heat [W]."""
        values, types = self.checked.values, {item.name: COMPONENT_TYPES[item.type]
                                              for item in self.checked.circuit.instances}
        widths, caps = [], []
        for column, name in enumerate(self.rings):
            own, rate, cap = values[name], 0.0, math.inf
            half = max(own_half_width(own), _NARROWEST * ring_half_width(own))
            turn = 2.0 * math.pi * own['length'] * own['group_index'] / own['resonance_wavelength']     # df / f = 1
            for other in self.moving:
                per_watt, response = warming[names.index(other), column], types[other].temperature
                if other == name:
                    rate += per_watt * abs(response.phase(own)) / half
                elif 'wavelength_per_kelvin' in response.slopes:             # a laser moves against the resonance
                    line = abs(values[other]['wavelength_per_kelvin']) / own['resonance_wavelength']
                    rate += per_watt * (line * turn / half + abs(values[other]['power_per_kelvin']))
                elif response.phase is not None:
                    change = per_watt * abs(response.phase(values[other]))
                    allowed = (0.5 * own_half_width(values[other]) if 'coupling' in values[other] else _LARGEST_TURN)
                    cap = min(cap, max(allowed, _NARROWEST) / change if change > 0.0 else math.inf)
            widths.append(1.0 / rate if rate > 0.0 else math.inf)
            caps.append(cap)
        return np.array(widths), np.array(caps)

    # ---- one temperature ----
    def named(self, heats) -> dict:
        return dict(zip(self.rings, np.asarray(heats, dtype=np.float64).tolist()))

    def variant(self, heats, strict=False):
        """The CheckedCircuit at the temperatures of these heats, with issues of its own. strict: with the circuit's
        policy for doubtful models, and its errors are final; else they are left to the run."""
        checked = self.checked
        settings = checked.settings if strict else {**checked.settings, 'model_check': WARNING}
        trial = replace(checked, issues=[], settings=settings, operating=dict(checked.operating),
                        parts=dict(checked.parts))
        absorbed = self.named(heats)
        if apply_state(trial, self.network, self.network.state(absorbed=absorbed), absorbed):
            build_parts(trial, self.moving)
        if trial.errors:
            if strict:
                self._hand_on(trial.issues)
            raise _EndOfRange(trial.errors[0].message)
        return trial

    def absorbed_in(self, trial, solve) -> tuple:
        """(absorbed light (rings,) [W], what else solve gives)."""
        try:
            lost, result = solve(trial, self.rings)
        except CircuitError as error:
            self._hand_on(error.issues)
        return self.share * np.maximum([lost[name] for name in self.rings], 0.0), result

    def _hand_on(self, issues):
        known = {(issue.path, issue.message) for issue in self.checked.issues}
        self.checked.issues.extend(issue for issue in issues if (issue.path, issue.message) not in known)
        self.checked.raise_errors()

    def fail(self, message):
        self.checked.add('error', ('instances', self.rings[0], 'absorbed_share'), message)
        self.checked.raise_errors()

    def absorbed(self, heats) -> np.ndarray:
        self.trials += 1
        if self.trials > _MOST_TRIALS:
            self.fail(f'the search for its temperatures took more than {_MOST_TRIALS} trials: the light could warm it '
                      'over very many linewidths')
        return self.absorbed_in(self.variant(heats), self.scan)[0]

    def slopes(self, heats, absorbed=None) -> np.ndarray:
        """(rings, rings) d absorbed / d heat; with the light absorbed at `heats` by one-sided differences."""
        result = np.empty((heats.size, heats.size))
        for column in range(heats.size):
            step = _SLOPE_STEP * min(self.width[column], self.cap[column], self.most[column])
            low, high = heats.copy(), heats.copy()
            high[column] += step
            if absorbed is None:
                low[column] = max(0.0, heats[column] - step)
            before = self.absorbed(low) if absorbed is None else absorbed
            result[:, column] = (self.absorbed(high) - before) / (high[column] - low[column])
        return result

    # ---- one ring: all states ----
    def all_states(self) -> list:
        """[(heat (1,), slopes (1, 1))], ascending."""
        from scipy.optimize import brentq

        def excess(heat):
            return float(self.absorbed(np.array([heat]))[0]) - heat

        most, width, cap = float(self.most[0]), float(self.width[0]), float(self.cap[0])
        least = _LEAST_STEP * min(width, cap)
        points, steps, roots, heat, end = [], [], [], 0.0, None              # steps: safe ones behind each point
        while True:
            try:
                points.append((heat, excess(heat)))
            except _EndOfRange as problem:
                if not points:
                    self.fail(str(problem))
                end = problem
                break
            if heat >= most or (heat == 0.0 and points[0][1] <= 0.0):        # the second: no light is lost in it
                break
            steps.append(min(_safe_step(heat, points[-1][1] + heat, width), cap))
            heat = min(heat + max(steps[-1], least), most)
        if points[0][1] <= 0.0:
            return [(np.zeros(1), np.zeros((1, 1)))]
        for place in range(1, len(points)):
            (before, left), (here, middle) = points[place - 1], points[place]
            if left * middle < 0.0 or middle == 0.0:
                roots.append(here if middle == 0.0 else brentq(excess, before, here, xtol=1e-12 * most, rtol=1e-10))
            elif place + 1 < len(points) and left * points[place + 1][1] > 0.0 and abs(middle) <= min(
                    abs(left), abs(points[place + 1][1])) and min(steps[place - 1:place + 1]) < least:
                roots.extend(_near_touch(excess, points[place - 1:place + 2], brentq, 1e-12 * most))
        if end is not None:
            self.checked.add('warning', ('instances', self.rings[0], 'absorbed_share'),
                             f'states of this ring were looked for up to {points[-1][0]:.3g} W of absorbed light only, '
                             f'beyond which a part does not work: {end}')
        return [(np.array([root]), self.slopes(np.array([root]))) for root in roots]

    # ---- several rings: where cold and hot ones go ----
    def followed(self) -> list:
        found = []
        for start in (np.zeros_like(self.most), self.most):
            try:
                heats = self._followed(start.copy())
            except _EndOfRange as problem:
                self.fail(f'on the way to its state a part does not work: {problem}')
            if heats is not None and not any(np.max(np.abs(heats - other)) <= 1e-5 * np.max(self.most)
                                             for other, _ in found):
                found.append((heats, self.slopes(heats)))
        return sorted(found, key=lambda state: float(state[0].sum()))

    def _followed(self, heats):
        """Heats at the end of d h / d t = absorbed(h) - h (t in thermal time constants), None where it has none."""
        identity = np.eye(heats.size)
        while True:
            absorbed = self.absorbed(heats)
            rest = absorbed - heats
            if np.max(np.abs(rest)) <= 1e-9 * max(np.max(absorbed), np.max(heats)):
                return heats
            limit = np.array([min(max(_safe_step(*state, cooling=True), 0.25 * state[2]), cap)
                              for state, cap in zip(zip(heats, absorbed, self.width), self.cap)])
            back = identity - self.slopes(heats, absorbed)
            slowest = float(np.min(np.linalg.eigvals(back).real))
            rate = 0.0 if slowest > 0.0 else -2.0 * slowest + 1e-3           # 1 / time step: a stable system
            while True:
                change = np.linalg.solve(rate * identity + back, rest)
                if np.all(np.abs(change) <= limit) or rate > 1e9:
                    break
                rate = 2.0 * rate + 0.1
            if np.max(np.abs(change)) <= 1e-13 * np.max(self.most):
                return None
            heats = np.clip(heats + change, 0.0, self.most)


def _safe_step(heat, absorbed, width, cooling=False) -> float:
    """How far the heat can grow before the absorbed light, a sum of Lorentz curves of half width `width` or more in the
    heat, can meet it; cooling: how far it can fall where it is above the absorbed light."""
    if not math.isfinite(width) or absorbed <= 0.0:
        return math.inf
    if absorbed > heat or cooling:                         # the light falls (cooling: grows) as fast as it can
        sign = 1.0 if absorbed > heat else -1.0
        low, high = 0.0, abs(absorbed - heat)
        for _ in range(50):
            middle = 0.5 * (low + high)
            light = absorbed * math.exp(-2.0 * sign * math.asinh(0.5 * middle / width))
            if sign * (light - heat - sign * middle) > 0.0:
                low = middle
            else:
                high = middle
        return low
    step = 0.0                                                               # it grows as fast as it can
    for _ in range(50):                                                      # from below to the first crossing
        step = 2.0 * width * math.sinh(0.5 * min(math.log((heat + step) / absorbed), 200.0))
        if step > 1e6 * (heat + width):
            return math.inf
    return step


def _near_touch(excess, points, brentq, accuracy) -> list:
    """The two states (or none) between three points of one sign whose middle one is closest to 0."""
    (left, _), (place, value), (right, _) = points
    sign, low, high = math.copysign(1.0, value), left, right
    golden = 0.5 * (3.0 - math.sqrt(5.0))
    for _ in range(40):
        ahead = high - place > place - low
        new = place + golden * (high - place) if ahead else place - golden * (place - low)
        other = excess(new)
        if sign * other < 0.0:
            return sorted((brentq(excess, left, new, xtol=accuracy, rtol=1e-10),
                           brentq(excess, new, right, xtol=accuracy, rtol=1e-10)))
        if sign * other < sign * value:
            low, high = (place, high) if ahead else (low, place)
            place, value = new, other
        else:
            low, high = (low, new) if ahead else (new, high)
    return []
