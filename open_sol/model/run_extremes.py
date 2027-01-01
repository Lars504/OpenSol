"""RunExtremes: what the derived values with `over_time` keep of a whole time-dependent run, at every step and not only
at the output times: the largest or smallest value with its time and place, or the time a level is first reached."""
import math
from dataclasses import dataclass

from ..core import gpu_memory, run_times
from .definition_sensor import needed_derived_values
from .analytic import PASSAGES, already_reached_text, not_reached_text, passage
from .expressions import ExpressionError, evaluate_scalar, referenced_names
from .session import ScalarNotReported


class LevelNotReached(ScalarNotReported):
    """A run that is still going has not reached the level of a derived value yet."""


@dataclass
class RunExtreme:
    """The extreme so far: value, its time [s] and, where the operation is max / min over fields, the [x, y(, z)] [m] of
    its sample in the drawn part (None otherwise). Of a level (PASSAGES): value and time are the time it was reached,
    nearest the value that came closest so far, last the (time [s], value) evaluated last."""
    value: float = math.nan
    time: float = math.nan
    position: list | None = None
    nearest: float = math.nan
    last: tuple | None = None

    def record(self) -> dict:
        return {'value': self.value, 'time': self.time, 'position': self.position}


def followed_values(spec) -> list:
    return [derived for derived in spec.derived_values if derived.over_time and derived.source is None]


def definition(derived) -> tuple:
    """What the followed value depends on: a value edited after the run has no extreme."""
    return (derived.expression, tuple(derived.selection), derived.operation, derived.point, derived.over_time,
            derived.exceeded_size, derived.exceeded_fraction, derived.level)


class RunExtremes:
    """Follows followed_values(session.spec): after_step() after every tick of the runner, and between two ticks after
    each accepted step of a physics that splits them (PhysicsSolver.on_accepted_step, attach() .. detach()) for the
    values that read that physics, and at the moments threshold switches act. Every evaluation reduces where the field
    lies (tensor meshes: on the device); one number reaches the host."""

    def __init__(self, session, warn):
        spec = session.spec
        self._session, self._warn = session, warn
        self._values = followed_values(spec)
        self._definitions = {derived.name: definition(derived) for derived in self._values}
        self.extremes = {derived.name: RunExtreme() for derived in self._values}
        # every derived value a followed one reads, in list order
        names = {needed.name for derived in self._values for needed in needed_derived_values(spec, derived.name)}
        self._needed = [derived for derived in spec.derived_values if derived.name in names]
        self._reads = {derived.name: self._physics_read(derived) for derived in self._values}
        self._warned = set()
        self._attached = []
        self.finished = False   # the run is over: a level not reached by now is not reached

    def _physics_read(self, derived) -> set:
        session = self._session
        read = set()
        for needed in needed_derived_values(session.spec, derived.name):
            try:
                names = referenced_names(needed.expression)
            except ExpressionError:   # reported by the evaluation
                continue
            read |= {table[name][0] for table in (session._field_names, session._scalar_names) for name in names
                     if name in table}
        return read

    def attach(self) -> None:
        """Follow the steps the physics take between two ticks, and the moments threshold switches act at."""
        if self._session.runner.switching is not None:
            self._session.runner.switching.on_moment = self.after_step
        for name in set().union(*self._reads.values()):
            solver = self._session.runner.physics[name]
            solver.on_accepted_step = lambda time, name=name: self._evaluate(time, name)
            self._attached.append(solver)

    def detach(self) -> None:
        if self._session.runner.switching is not None:
            self._session.runner.switching.on_moment = None
        for solver in self._attached:
            solver.on_accepted_step = None
        self._attached = []

    def after_step(self, at_start=False) -> None:
        """The state at the runner's time; at_start: the initial state, where a number no physics reports yet is no
        problem."""
        self._evaluate(self._session.time, at_start=at_start)

    @run_times.timed(run_times.OUTPUT_STEP, 'extremes over time')
    def _evaluate(self, time, physics=None, at_start=False) -> None:
        session = self._session
        followed = {derived.name for derived in self._values
                    if physics is None or physics in self._reads[derived.name]}
        numbers, failed = {}, set()
        with session.at_time(time), session.shared_field_reads():
            for derived in self._needed:
                name = derived.name
                try:
                    value = float(session.derived_value(derived, earlier=numbers, at_this_state=True))
                except Exception as exc:   # text only: user input, as Session.derived_values
                    if gpu_memory.is_out_of_memory(exc):
                        raise
                    waits = at_start and (isinstance(exc, ScalarNotReported) or bool(failed))
                    failed.add(name)
                    numbers[name] = math.nan
                    if not waits:
                        self._tell(name, f'{type(exc).__name__}: {exc}')
                    continue
                if name in followed:
                    if math.isnan(value) and not (at_start and failed):
                        self._tell(name, 'it is not a number')
                    self._compare(derived, value, time)
                numbers[name] = self.extremes[name].value if name in self.extremes else value

    def _compare(self, derived, value, time) -> None:
        extreme = self.extremes[derived.name]
        if derived.over_time in PASSAGES:
            if not math.isnan(value):
                self._pass_level(derived, extreme, value, float(time))
            return
        better = value > extreme.value if derived.over_time == 'max' else value < extreme.value
        if better or (math.isnan(extreme.value) and not math.isnan(value)):
            position = (self._session.extreme_position(derived.expression) if derived.operation in ('max', 'min')
                        else None)
            self.extremes[derived.name] = RunExtreme(value, float(time), position)

    def _pass_level(self, derived, extreme, value, time) -> None:
        """The first time the value reaches its level, linear between two evaluations."""
        last, extreme.last = extreme.last, (time, value)
        if not math.isnan(extreme.value):
            return
        level, sign = self._level(derived), 1.0 if derived.over_time == 'rises_to' else -1.0
        if sign * (value - level) >= 0.0:
            if last is None:
                self._warn(f"derived value '{derived.name}': "
                           + already_reached_text(derived.over_time, level, value, 't', time))
            extreme.value = extreme.time = time if last is None else passage(*last, time, value, level)
        elif math.isnan(extreme.nearest) or sign * (value - extreme.nearest) > 0.0:
            extreme.nearest = value

    def _level(self, derived) -> float:
        return evaluate_scalar(derived.level, self._session.parameters)

    def _tell(self, name, text) -> None:
        if name not in self._warned:
            self._warned.add(name)
            self._warn(f"derived value '{name}' over time at t = {self._session.time:.6g} s: {text} (that step is left "
                       'out; further ones are not reported)')

    def value(self, derived) -> float:
        """The extreme of `derived` so far; of a level the time it was reached, LevelNotReached before (ValueError once
        the run is over)."""
        if self._definitions.get(derived.name) != definition(derived):
            raise ValueError('over_time: this value was not followed during the run (it is new or was changed since); '
                             'run the study again')
        extreme = self.extremes[derived.name]
        if derived.over_time in PASSAGES and math.isnan(extreme.value) and extreme.last is not None:
            text = not_reached_text(derived.over_time, self._level(derived), extreme.nearest, 't', extreme.last[0])
            raise ValueError(text) if self.finished else LevelNotReached(text)
        return extreme.value

    def records(self) -> dict:
        """{name: {value, time [s], position [m] or None}} (summary derived_extremes)."""
        return {name: extreme.record() for name, extreme in self.extremes.items()}

    def texts(self) -> list:
        """One line per followed value with a number."""
        lines = []
        for derived in self._values:
            extreme = self.extremes[derived.name]
            if math.isnan(extreme.value):
                continue
            if derived.over_time in PASSAGES:
                lines.append(f"derived value '{derived.name}': {derived.over_time} {self._level(derived):g} at "
                             f't = {extreme.value:.6g} s')
                continue
            place = '' if extreme.position is None else ' at ({}) m'.format(
                ', '.join(f'{value:.6g}' for value in extreme.position))
            word = 'largest' if derived.over_time == 'max' else 'smallest'
            lines.append(f"derived value '{derived.name}': {word} over the run {extreme.value:.6g}, "
                         f't = {extreme.time:.6g} s{place}')
        return lines
