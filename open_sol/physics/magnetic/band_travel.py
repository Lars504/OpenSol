"""Mechanics of a dynamic mover with travel stops and a return spring (MovingBand.travel and RigidRotor.travel of
moving_band: the 2D bands, the 3D sliding rotor; a solenoid plunger, a relay armature, a limited-angle rotor):
    J dw/dt = T_em - T_load(t, w, x) - b w - (P + k x) + R,   dx/dt = w,   lower <= x <= upper,
R the reaction of a stop, in the band's coordinates (x = theta [rad], N m; a linear band's phase k X).
BandTravel.advance is one field step: a pure function of the committed (x, w) and the step-end T_em, held over the step,
so the angle loop of the solver (2D _solve_motion, 3D _turning_step) calls it per trial and commits the accepted
TravelStep.

The step is flown in flights between events. A flight is one step of the two-stage L-stable SDIRK2 method (gamma = 1 -
1 / sqrt 2, each stage a moving_band.implicit_speed solve): exact for constant forces (parabolas: free fall, rebound),
no ringing with strong friction, for the spring's angular frequency w_s a period error 0.040 (w_s h)^2 and a relative
energy loss 0.0074 (w_s h)^4 per flight h, which _SPRING_PHASE bounds. Events are located inside the step:
- a stop: the flight time to it by false position on the flight's end point, monotone once a flight that turns round is
  split at its turning point. The position is then the stop's bitwise: it never overshoots.
- the impact there: w -> -e w (Newton's restitution), loss (1 - e^2) J w^2 / 2.
- rest: a rebound whose height J w^2 / (2 |force at rest|) is at most the position tolerance of the angle loop ends (the
  loop cannot tell it from the stop, and with e < 1 the rebounds shrink by e^2 without end: Zeno); its energy is lost.
- hold: at rest on a stop the reaction balances the net force at the step END while that presses on the stop; it never
  pulls: once the net force turns away the mover leaves, from the start of that step.
Accuracy: the event times are those of the motion under the step's T_em, to round-off. T_em itself is a right-point
value (first order in the time step): a force that changes smoothly acts about half a step early, and so do the impact
and the release. An eddy-current drag -c w on the mover is seen as -c (mean speed of the step): the end speed rings once
c dt / J > 2 (the backward Euler of a band without stops and spring does not): resolve J / c. Energy: T_em dx =
d(kinetic) + d(spring) + friction + load + impact losses, exact for constant T_load and b = k = 0, else to the errors
above. Host floats only."""
import math
from typing import NamedTuple

from .moving_band import implicit_speed

_GAMMA = 1.0 - math.sqrt(0.5)   # stage fraction of the L-stable SDIRK2
_SPRING_PHASE = 0.1        # rad: largest flight x the spring's angular frequency (period error 4e-4)
_MAX_FLIGHTS = 50_000      # flights per field step (a rebound takes two)
_EVENT_ITERATIONS = 200    # false-position iterations of one event (superlinear; bisection's worst case is ~50)
_HALF_WAY = 1e-9           # of a pitch: a stop half-way between two mesh positions reaches both
_EVENT_SHARE = 1e-2        # a stop is hit to this fraction of the position tolerance, then the position set to it


def travel_problems(start, lower_stop=None, upper_stop=None, restitution=0.0, spring_stiffness=0.0,
                    spring_preload=0.0, unit='m') -> list:
    """What is wrong with the stops (positions [unit]; None: absent), restitution and spring of a mover starting at
    `start` [unit]: texts, [] when sound. Shared by the bands and the model validation."""
    problems = [f'{name} must be finite, got {value}'
                for name, value in (('lower_stop', lower_stop), ('upper_stop', upper_stop),
                                    ('spring_stiffness', spring_stiffness), ('spring_preload', spring_preload))
                if value is not None and not math.isfinite(value)]
    if not 0.0 <= restitution <= 1.0:
        problems.append(f'restitution must lie in 0 (no bounce) .. 1 (elastic), got {restitution:g}')
    if spring_stiffness < 0.0:
        problems.append(f'spring_stiffness must be >= 0, got {spring_stiffness:g}')
    if problems:
        return problems
    low = -math.inf if lower_stop is None else lower_stop
    high = math.inf if upper_stop is None else upper_stop
    if not low < high:
        return [f'lower_stop {low:g} {unit} must be below upper_stop {high:g} {unit}']
    if not low <= start <= high:
        return [f'the start position {start:.9g} {unit} lies outside the stops {low:.9g} .. {high:.9g} {unit} '
                '(positions count from the meshed place, as the start position does)']
    return []


def mover_travel(label, inertia, damping, load, tolerance, start, unit, scale, force_scale, lower_stop=None,
                 upper_stop=None, restitution=0.0, spring_stiffness=0.0, spring_preload=0.0):
    """The BandTravel of a dynamic mover (inertia, damping, load(t, w, x), position tolerance in its own coordinates)
    from its settings: stops [unit] (None: no stop), restitution, spring_stiffness and spring_preload in the reported
    units ([N m/rad], [N m]; [N/m], [N]). scale: own coordinate per unit; force_scale: own torque per reported one;
    start: the initial position [unit]. ValueError naming `label` for unsound settings."""
    problems = travel_problems(start, lower_stop, upper_stop, restitution, spring_stiffness, spring_preload, unit)
    if problems:
        raise ValueError(f'{label}: ' + '; '.join(problems))
    return BandTravel(label, inertia, damping, load, tolerance,
                      -math.inf if lower_stop is None else scale * float(lower_stop),
                      math.inf if upper_stop is None else scale * float(upper_stop), restitution,
                      force_scale ** 2 * float(spring_stiffness), force_scale * float(spring_preload))


def positions_between(lower, upper, pitch) -> tuple:
    """(first, last) of the whole numbers m with m pitch within half a pitch of a place in lower .. upper (-inf / inf:
    no stop, the same back): the mesh positions a rotor between its stops can stand on."""
    first = math.ceil(lower / pitch - 0.5 - _HALF_WAY) if math.isfinite(lower) else lower
    last = math.floor(upper / pitch + 0.5 + _HALF_WAY) if math.isfinite(upper) else upper
    return first, last


def bracketed_root(evaluate, end, value_start, value_end, tolerance):
    """The item of evaluate(x) -> (item, value) at a root of value between 0 (value_start) and `end` (value_end, the
    opposite sign): |value| <= tolerance, or x to round-off (a jump); false position (Illinois). None when
    _EVENT_ITERATIONS do not find it."""
    low, high, value_low, value_high = 0.0, end, value_start, value_end
    kept = 0   # the end the last iterate left in place
    for _ in range(_EVENT_ITERATIONS):
        trial = low - value_low * (high - low) / (value_high - value_low)
        if not low < trial < high:
            trial = 0.5 * (low + high)
        item, found = evaluate(trial)
        if abs(found) <= tolerance or high - low <= 4e-16 * end:
            return item
        if (found > 0.0) == (value_high > 0.0):
            high, value_high = trial, found
            value_low *= 0.5 if kept == -1 else 1.0
            kept = -1
        else:
            low, value_low = trial, found
            value_high *= 0.5 if kept == 1 else 1.0
            kept = 1
    return None


class TravelStep(NamedTuple):
    """One field step of the motion: the end state and the step's own sums [J] (friction b w^2, load T_load w, impact
    loss), the impacts and the stop's reaction on the mover at the step end (0 off the stops)."""
    theta: float
    speed: float
    friction: float
    load: float
    impact_loss: float
    impacts: int
    contact: float

    def book(self, mover) -> None:
        """Accept the step on `mover` (MovingBand, RigidRotor): its cumulative energies [J] and impact count, the
        stop's reaction."""
        mover.friction_energy += self.friction
        mover.load_energy += self.load
        mover.impact_loss += self.impact_loss
        mover.impacts += self.impacts
        mover.contact_torque = self.contact


class _Flight(NamedTuple):
    duration: float
    theta: float
    speed: float
    stage_theta: float
    stage_speed: float


class BandTravel:
    """Stops lower / upper (-inf / inf: none), restitution e, spring torque -(preload + stiffness x) and the inertia J,
    damping b and load(t, w, x) of one band, all in its own coordinates; tolerance: the angle loop's. No state."""

    def __init__(self, label, inertia, damping, load, tolerance, lower=-math.inf, upper=math.inf, restitution=0.0,
                 stiffness=0.0, preload=0.0):
        self.label = label
        self.inertia, self.damping, self._load = float(inertia), float(damping), load
        self.tolerance = float(tolerance)
        self.lower, self.upper, self.restitution = float(lower), float(upper), float(restitution)
        self.stiffness, self.preload = float(stiffness), float(preload)
        self._stopped = math.isfinite(self.lower) or math.isfinite(self.upper)
        self._longest = math.inf if self.stiffness == 0.0 else _SPRING_PHASE * math.sqrt(self.inertia / self.stiffness)

    def clip(self, theta) -> float:
        """theta within the stops."""
        return min(max(theta, self.lower), self.upper)

    def spring_energy(self, theta) -> float:
        """Energy [J] put into the spring from position 0 to theta: P x + k x^2 / 2."""
        return theta * (self.preload + 0.5 * self.stiffness * theta)

    def _side(self, theta) -> int:
        """-1 on the lower stop, 1 on the upper one, 0 between them."""
        return -1 if theta <= self.lower else 1 if theta >= self.upper else 0

    def _force_at_rest(self, time, theta, torque) -> float:
        return torque - self.preload - self.stiffness * theta - self._load(time, 0.0, theta)

    def _stage(self, time, duration, theta, speed, torque) -> float:
        """Backward-Euler speed: the spring at the end position joins the damping and the torque exactly."""
        return implicit_speed(self.inertia, self.damping + self.stiffness * duration, self._load, speed, theta, time,
                              duration, torque - self.preload - self.stiffness * theta, self.label)

    def _flight(self, start, duration, theta, speed, torque) -> _Flight:
        """Free motion (stops ignored) over `duration` from (theta, speed) at the time `start`."""
        part, rest = _GAMMA * duration, (1.0 - _GAMMA) * duration
        stage_speed = self._stage(start + part, part, theta, speed, torque)
        middle = theta + rest * stage_speed
        carried = speed + (stage_speed - speed) * (1.0 - _GAMMA) / _GAMMA
        end_speed = self._stage(start + duration, part, middle, carried, torque)
        return _Flight(duration, middle + part * end_speed, end_speed, theta + part * stage_speed, stage_speed)

    def _event(self, start, theta, speed, torque, flight, value, first, tolerance) -> _Flight:
        """The shorter flight at whose end value(flight) = 0 (|value| <= tolerance, or the time to round-off), between
        its value `first` at duration 0 and the opposite sign at `flight` (bracketed_root)."""
        def evaluate(duration):
            shorter = self._flight(start, duration, theta, speed, torque)
            return shorter, value(shorter)
        found = bracketed_root(evaluate, flight.duration, first, value(flight), tolerance)
        if found is not None:
            return found
        raise RuntimeError(f'{self.label}: the time of an impact or turning point after t = {start:.9g} s was not '
                           'found (a load that jumps with position or speed?): smooth the load or use a smaller '
                           'time_step')

    def _rebound(self, time, theta, speed, side, torque) -> float:
        """Speed after the impact on the stop `side`: -e speed, 0 when that rebound stays within the tolerance."""
        rebound = self.restitution * abs(speed)
        pressing = side * self._force_at_rest(time, theta, torque)
        if rebound == 0.0 or 0.5 * self.inertia * rebound ** 2 <= pressing * self.tolerance:
            return 0.0
        return -side * rebound

    def advance(self, time, dt, theta, speed, torque) -> TravelStep:
        """The step of length dt ending at `time` from (theta, speed) under the electromagnetic `torque`."""
        friction = load = impact_loss = 0.0
        impacts = 0
        left = dt
        for _ in range(_MAX_FLIGHTS):
            side = self._side(theta)
            if side and side * speed > 0.0:
                after = self._rebound(time - left, theta, speed, side, torque)
                impact_loss += 0.5 * self.inertia * (speed ** 2 - after ** 2)
                impacts += 1
                speed = after
            if left <= 0.0 or (side and speed == 0.0 and side * self._force_at_rest(time, theta, torque) >= 0.0):
                break
            start = time - left
            flight = self._flight(start, min(left, self._longest), theta, speed, torque)
            end_theta, end_speed = flight.theta, flight.speed
            if self._stopped:
                if speed * end_speed < 0.0:
                    flight = self._event(start, theta, speed, torque, flight, lambda item: item.speed, speed,
                                         1e-12 * max(abs(speed), abs(end_speed)))
                    end_theta, end_speed = flight.theta, 0.0
                beyond = self.lower if end_theta < self.lower else self.upper if end_theta > self.upper else None
                if beyond is not None and beyond == theta:   # it never left the stop: the load turned inside the step,
                    impact_loss += 0.5 * self.inertia * speed ** 2   # or stops a small rebound at once
                    speed = 0.0
                    break
                if beyond is not None:
                    tolerance = _EVENT_SHARE * self.tolerance + 4e-16 * abs(beyond)
                    flight = self._event(start, theta, speed, torque, flight, lambda item: item.theta - beyond,
                                         theta - beyond, tolerance)
                    end_theta, end_speed = beyond, flight.speed
            duration = flight.duration
            first, second = (1.0 - _GAMMA) * duration, _GAMMA * duration   # the method's weights
            friction += self.damping * (first * flight.stage_speed ** 2 + second * flight.speed ** 2)
            load += (first * flight.stage_speed * self._load(start + second, flight.stage_speed, flight.stage_theta)
                     + second * flight.speed * self._load(start + duration, flight.speed, flight.theta))
            left = left - duration if duration < left else 0.0
            theta, speed = end_theta, end_speed
        else:
            raise RuntimeError(f'{self.label}: more than {_MAX_FLIGHTS} rebounds or spring oscillations in the step of '
                               f'{dt:.3g} s to t = {time:.6g} s: use a smaller time_step, or a smaller restitution '
                               '(near 1 a pressed mover hardly comes to rest)')
        side = self._side(theta)
        contact = 0.0
        if side and speed == 0.0:
            contact = -side * max(side * self._force_at_rest(time, theta, torque), 0.0)
        return TravelStep(theta, speed, friction, load, impact_loss, impacts, contact)


class PositionBracket:
    """Safeguard of the solver's secant loop on r(theta) = theta_n+1(T_em(theta)) - theta beside stops and springs: r is
    continuous (to the tolerance) but kinked at impacts, and r >= 0 at the lower, r <= 0 at the upper stop, so a root
    lies between the last thetas of either sign."""

    def __init__(self, travel):
        self._low, self._high = travel.lower, travel.upper
        self._low_tried = self._high_tried = False

    def next(self, theta, residual, proposal) -> float:
        """The next trial after r(theta) = residual: the proposal inside the bracket, else a stop not tried yet, else
        the middle (one side open: the fixed-point step)."""
        if residual > 0.0:
            self._low, self._low_tried = theta, True
        else:
            self._high, self._high_tried = theta, True
        if self._low < proposal < self._high:
            return proposal
        if proposal >= self._high and not self._high_tried:
            return self._high
        if proposal <= self._low and not self._low_tried:
            return self._low
        if math.isfinite(self._low) and math.isfinite(self._high):
            return 0.5 * (self._low + self._high)
        return theta + residual
