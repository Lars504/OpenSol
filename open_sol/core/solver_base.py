"""PhysicsSolver ABC: the solver contract (prepare, step, dt_limit, state, inject_source) every physics implements.
quasi_static_step: the step() skeleton of the quasi-static solvers (dt_limit inf). ResultNotSolved: a feature result
the last solve does not define; ResultNotApplicable: one that the study type of the run does not fill."""
import math
from abc import ABC, abstractmethod
from functools import lru_cache


# PhysicsSolver.long_step: what step(t, dt) does with dt > dt_limit()
ONE_LONG_STEP = 'one_step'     # one implicit step over dt: stable, but its time error grows with dt (the runner warns)
SUB_STEPS = 'sub_steps'        # sub-steps of at most dt_limit() inside: nothing lost


class ResultNotSolved(RuntimeError):
    """A feature result the last solve does not define (support reactions while a vibration mode is shown): the result
    views show its text as a note, not as a failure."""


class ResultNotApplicable(ResultNotSolved):
    """The result of a feature that only `studies` (study type names, FeatureType.result_studies) fill, asked for in a
    run of another study: nothing is missing or wrong. effect: what the feature does there ('': nothing to tell)."""

    def __init__(self, message, studies=(), effect=''):
        super().__init__(message)
        self.studies, self.effect = tuple(studies), effect


def quasi_static_step(t, dt, re_solve: bool, solve, record_probes) -> None:
    """step(t, dt) of a quasi-static solver (dt_limit inf; structure_conventions "Solver contract"): solve() when
    re_solve, then record_probes(t, replace_same_time) after a re-solve and at every dt None / inf call (stationary
    iteration, end-of-run flush), never on unchanged time steps; replace_same_time = t > 0 (a re-solve at the same
    time replaces the sample, stationary iterations at t = 0 keep one each). t None = 0."""
    t = 0.0 if t is None else float(t)
    if re_solve:
        solve()
    if re_solve or dt is None or not math.isfinite(dt):
        record_probes(t, t > 0.0)


class SessionClosedError(RuntimeError):
    """A read of a solver, domain or part of a session that is closed."""


def _closed_read(part, name):
    """__getattribute__ of a part of a closed session."""
    if name.startswith('__') and name.endswith('__'):   # Python's own: isinstance, repr, copy
        return object.__getattribute__(part, name)
    raise SessionClosedError(
        f"{part.__dict__['was']} belongs to a closed session and holds nothing any more, asked for {name!r}: read it "
        'before the session closes (what a solve returned stays readable), or take the value from Results')


def _closed_write(part, name, _value):
    _closed_read(part, name)


@lru_cache(maxsize=None)
def closed_kind(kind) -> type:
    """The class drop_attributes gives to objects of class kind: every read or write raises SessionClosedError. No
    AttributeError: getattr(solver, name, default) and hasattr would take it for a value the solver does not have. A
    subclass, since Python changes the class of an object only within one layout."""
    return type(kind)(f'Closed{kind.__name__}', (kind,), {
        'is_closed_part': True, '__getattribute__': _closed_read, '__setattr__': _closed_write})


def drop_attributes(holders) -> None:
    """Empty the objects of this package among holders, and the solvers and the parts marked `one_session = True` that
    they hold, which breaks the reference cycles through them: a closed session then frees its arrays at once, not at
    the next collection of Python, which counts objects, not bytes. From then on a read of one fails (closed_kind).
    Only for objects that one session owns (never a mesh, a spec or a result: those stay whole for whoever keeps
    them)."""
    pending = list(holders)
    while pending:
        holder = pending.pop()
        attributes, kind = getattr(holder, '__dict__', None), type(holder)
        if not attributes or hasattr(kind, 'is_closed_part') or not kind.__module__.startswith('open_sol.'):
            continue
        for value in attributes.values():
            entries = (value.values() if isinstance(value, dict)
                       else value if isinstance(value, (list, tuple)) else (value,))
            pending.extend(entry for entry in entries
                           if isinstance(entry, PhysicsSolver) or getattr(type(entry), 'one_session', False))
        name = attributes.get('name')
        attributes.clear()
        attributes['was'] = f'{kind.__name__} {name!r}' if isinstance(name, str) else kind.__name__
        object.__setattr__(holder, '__class__', closed_kind(kind))


class PhysicsSolver(ABC):

    name: str = "unnamed"
    material_schema: dict = {}
    coordinate_grids: tuple = ('cartesian',)   # Domain.coordinates grids it solves on (Simulation.add_physics checks)
    # ONE_LONG_STEP / SUB_STEPS of a solver whose step(t, dt) is valid above dt_limit(); None: it is not (an explicit
    # scheme at its stability limit), so the runner refuses every * dt_sync > dt_limit
    long_step: str | None = None
    solved_start: float | None = None   # start_is_solved
    # True: a time-stepping solver whose run starts from the steady state of its inputs at the start time, which its
    # step(t, inf) solves (setting initial_state 'static_equilibrium'): MultiphysicsRunner.start, study
    # ._solve_steady_start
    starts_steady = False
    # source slots that take a rate (heat or carriers per second and volume): a time-stepping solver steps last in a
    # tick when a coupling fills one of them with what another physics does during that tick (MultiphysicsRunner
    # ._driven_names). driven_slots: those that couplings fill so in this run, set by the runner; what they hold acts
    # from the first step on and is no part of the state a run starts from
    rate_slots: tuple = ()
    driven_slots = frozenset()
    storage_materials = frozenset()   # material arrays that act on time steps only: no part in a steady start state

    @abstractmethod
    def prepare(self, domain) -> None:
        ...

    @abstractmethod
    def step(self, t: float, dt: float) -> None:
        ...

    @abstractmethod
    def dt_limit(self) -> float:
        ...

    @abstractmethod
    def state(self) -> dict:
        ...

    def solve_start(self, t) -> None:
        """Time-stepping solvers (dt_limit finite): make the state a run from time t starts from, when the first step
        would compute it, so state() shows it before; no step, no probe sample (MultiphysicsRunner.start). The first
        step(t, dt) then starts from it. Nothing to do where state() holds the initial state since finalize."""

    # callback(t) after every accepted step between t and t + dt of a step(t, dt) that splits it (not after the last
    # one), with state() and the fields at t: model.run_extremes. None: nobody listens
    on_accepted_step = None

    # --- stages of a time-dependent run (MultiphysicsRunner.change_step) ---
    variable_time_step = False   # True: set_time_step works at any time of a run, and step(t, dt) at any dt

    def time_step_refusal(self) -> str:
        """Why the time step cannot change during the run ('' : it can); once built."""
        return '' if self.variable_time_step else 'its time step is fixed by its mesh and scheme'

    def set_time_step(self, time_step) -> None:
        """The longest step [s] from now on (dt_limit); a factor kept for the old one may go, the history stays. A
        solver that keeps more of its time step than the attribute overrides this."""
        self.time_step = float(time_step)

    def start_is_solved(self, t, dt) -> bool:
        """For a quasi-static solver without a dirty check (`solves_every_step`), first thing in step(t, dt): True once
        for the first time step of a run whose start solved this t already (MultiphysicsRunner.start sets solved_start),
        a step that would only repeat that solve and its probe sample."""
        solved, self.solved_start = self.solved_start, None
        return solved is not None and solved == t and dt is not None and math.isfinite(dt)

    def inject_source(self, name: str, array) -> None:
        raise NotImplementedError(
            f"{type(self).__name__} does not accept external source '{name}'"
        )

    def finalize(self) -> None:
        """Called once through Simulation.finalize (model.builder after all features and the first state-dependent
        material evaluation; Simulation.run's first call in scripts)."""

    def materials_changed(self, names) -> None:
        """MaterialGrid arrays named in `names` were rewritten in place."""

    # --- steps taken back (coupling.threshold_switch: a tick is split where a switch acts) ---
    def repeat_refusal(self) -> str:
        """Why the last step cannot be taken back ('' : it can, through step_state / restore_step). A solver that
        overrides it: a stepped one keeps everything the next step(t, dt) starts from, at any dt; a quasi-static one
        (dt_limit inf) must solve the same state again from the same inputs, whatever it solved in between."""
        return 'its solver cannot take a step back'

    @property
    def follows_inputs(self) -> bool:
        """A step balances the inputs of its end, so the physics that feed it step first where steps are taken back."""
        return False

    def step_state(self):
        """What restore_step needs to take back the steps made after this call (inputs excluded: sources, materials
        and drives stay as they are); on the run backend, never a host copy of device arrays."""
        raise NotImplementedError(f'{type(self).__name__}: {self.repeat_refusal()}')

    def restore_step(self, state) -> None:
        """Back to step_state's state, probe samples included; `state` stays usable for another call."""
        raise NotImplementedError(f'{type(self).__name__}: {self.repeat_refusal()}')

    def accept_step(self, state) -> None:
        """The step made since step_state gave `state` stays: a message that its repeats left out is made now.
        Changes no result."""

    n_unconverged_taken_back = 0   # of n_unconverged: solves of steps taken back, which nobody is told of

    def scalars(self) -> dict:
        """{name: float} of the current solution (PhysicsType.scalar_outputs names; derived values read them as
        <physics>_<name>); a declared name missing here has no value in this run."""
        return {}
