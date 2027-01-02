"""MultiphysicsRunner: steps named physics solvers in whole ticks of a shared dt_sync (per-solver stride) and
applies the couplings."""
import contextlib
import math
import warnings

from ..core import run_times
from ..core.solver_base import ONE_LONG_STEP, SUB_STEPS
from .loop_delays import loop_delays, written_physics
from .material_update import TimeDependentUpdate
from .slot_sum import LOSS_FIELDS, SlotSum, slot_contributions, written_slots

# of a run that starts from a steady state, the values of t of the first step are taken this share of a time step after
# its start: a value that changes at the start itself, where(t > 0, after, before), is `before` in the steady state and
# `after` from the first step on
JUST_AFTER = 1e-9
# run times (core.run_times): from this many ticks between two steps on, a physics or coupling of the tick loop has a
# span of its own on the gpu too (a wait at both edges); below it the loop is timed as a whole
SLOW_STEP_TICKS = 50
_NOTHING = contextlib.nullcontext()


def coupling_label(coupling) -> str:
    """Name of a coupling in the run times and messages."""
    return getattr(coupling, 'name', '') or type(coupling).__name__


def coupling_span(coupling):
    """Span of one transfer outside the tick loop."""
    return run_times.span(run_times.COUPLINGS_STEP, coupling_label(coupling), sync=True)


class LoopTimes:
    """Run times of one chunk of a tick loop: a context manager around the chunk, whose own span is that of the most
    frequent physics (`loop:<a>+<b>` when several step too often to be told apart, core.run_times
    .tells_steps_apart), and `of(solver or coupling)`, the span around each step of the others. In a loop timed as a
    whole the frequent couplings are part of it."""

    def __init__(self, solvers, couplings=()):
        """solvers, couplings: [(object, ticks between its steps)]."""
        self._times = run_times.active()
        self._spans = {}
        if self._times is None or not solvers:
            self._span = _NOTHING
            return
        apart = self._times.tells_steps_apart
        fast = [solver.name for solver, ticks in solvers if ticks < SLOW_STEP_TICKS]
        first = min(solvers, key=lambda entry: entry[1])[0]
        together = len(fast) > 1 and not apart
        self._key = run_times.loop_step(fast) if together else run_times.work_step(first.name)
        self._span = self._times.span(self._key, run_times.STEP, sync=True)   # a chunk ends in a wait anyway
        for solver, ticks in solvers:
            if solver is not first and (apart or ticks >= SLOW_STEP_TICKS):
                self._spans[id(solver)] = self._times.span(run_times.work_step(solver.name), run_times.STEP,
                                                           **self._waits(ticks))
        for coupling, ticks in couplings:
            if apart or ticks >= SLOW_STEP_TICKS:
                self._spans[id(coupling)] = self._times.span(run_times.COUPLINGS_STEP, coupling_label(coupling),
                                                             **self._waits(ticks))

    @staticmethod
    def _waits(ticks) -> dict:
        return {'sync': True} if ticks >= SLOW_STEP_TICKS else {'queued': True}

    def of(self, stepped):
        return self._spans.get(id(stepped), _NOTHING)

    def __enter__(self):
        self._span.__enter__()
        return self

    def __exit__(self, *exception):
        self._span.__exit__(*exception)

    def ticks(self, n) -> None:
        """The chunk ran n ticks: the calls of its span."""
        if self._span is not _NOTHING and n > 1:
            self._times.count(self._key, run_times.STEP, n - 1)


class MultiphysicsRunner:
    """Steps named solvers in whole ticks of a shared dt_sync (per-solver stride), then applies couplings."""

    # Ticks per solve below which a `solves_every_step` quasi-static solver dominates the run time (as the heat
    # validation's MIN_EM_STEPS_PER_SOLVE).
    _MIN_TICKS_PER_SOLVE = 100

    def __init__(self):
        self.physics = {}
        self.strides = {}
        self.couplings = []
        self.t = 0.0
        self.tick = 0
        self.solved = set()   # physics a stationary solve has returned for in this run (with tick 0: the solved ones)
        self._prepared = False
        self._dt_sync = math.inf
        self._schedule = ()
        self._coupling_schedule = ()
        # trailing transient solvers (prepare) step at the end of their window, after the couplings that fill
        # it: (name, solver, stride); _closing = those steps and the couplings that read them in the order of the tick:
        # (name or '', solver or coupling, every, phase)
        self._trailing_schedule = ()
        self._closing = ()
        self._covered_tick = {}   # trailing solver name -> tick its last step reached
        self._hand_off = None   # the uncoupled stride-1 solvers of advance_uncoupled, None = tick loop
        self._start_couplings = ()   # _start_transfer entries: transferred once before tick 0 of a run (start)
        self._started = False         # start() ran for a run that has not ticked yet
        self._just_after = None       # (start time, the time just after it) once a steady start is over: value_time
        self.switching = None   # threshold_switch.ThresholdSwitching of a time run with switches: it runs the ticks
        self.prepare_warnings = []
        self._own_steps = {}   # physics name -> its dt_limit as built, while change_step has put others in place
        self.long_step_warnings = {}   # physics name -> its part of prepare_warnings the builder reports (_long_steps)

    def add(self, name: str, solver, every: int = 1):
        if name in self.physics:
            raise ValueError(f"physics '{name}' is already attached")
        if int(every) < 1:
            raise ValueError(f"physics '{name}': every must be >= 1, got {every}")
        solver.name = name
        self.physics[name] = solver
        self.strides[name] = int(every)
        self._prepared = False

    def add_coupling(self, coupling):
        """Attach a coupling; E13 contributor terms (also those of a CouplingGroup) join the SlotSum of their (target,
        slot), created at the position of its first contributor. A slot has either SlotSum or overwriting writers."""
        for attr in ('apply', 'apply_now', 'flush', 'source_fields', 'every'):
            if not hasattr(coupling, attr):
                raise TypeError(f"coupling {coupling!r} lacks '{attr}' (coupling protocol: "
                                f"apply, apply_now, flush, source_fields, every)")
        contributions = slot_contributions(coupling)
        if not contributions:
            self._check_slot_writers(written_slots(coupling), coupling, sums=True)
            self.couplings.append(coupling)
        for term, every, after_source_step in contributions:
            self._slot_sum(term).add(term, every, after_source_step)
        self._prepared = False

    def follow_omega(self, physics_name, omega):
        """Before a study solves frequency-domain physics `physics_name` at omega [rad/s]: its slots whose reference
        index counts undamped poles at another omega transfer again at this one (SlotSum.follow_omega)."""
        for coupling in self.couplings:
            if isinstance(coupling, SlotSum) and coupling.target == physics_name:
                coupling.follow_omega(self.physics, omega)

    def _slot_sum(self, term):
        """The SlotSum of a contributor term's (target, slot), appended to couplings when new."""
        slot = (term.target, term.target_input)
        for coupling in self.couplings:
            if isinstance(coupling, SlotSum) and (coupling.target, coupling.target_input) == slot:
                return coupling
        self._check_slot_writers({slot}, term, sums=False)
        slot_sum = SlotSum(term.target, term.target_input, term.contribution)
        if term.contribution == 'index':
            self._check_shared_index(term)
        self.couplings.append(slot_sum)
        return slot_sum

    def _check_shared_index(self, term):
        """ValueError when an 'index' SlotSum of another target already writes this permittivity of the same materials:
        n0 would be taken from the shifted index."""
        def materials(name):
            return getattr(getattr(self.physics.get(name), 'domain', None), 'materials', None)

        own = materials(term.target)
        for other in self.couplings:
            if (isinstance(other, SlotSum) and other.contribution == 'index' and other.target != term.target
                    and other.target_input == term.target_input and own is not None
                    and materials(other.target) is own):
                raise ValueError(f"'{other.target}' and '{term.target}' share one mesh, so the index change written to "
                                 f"'{term.target_input}' of each would be counted twice: give each its own mesh")

    def _check_slot_writers(self, slots, coupling, sums):
        """ValueError when an attached SlotSum (sums) or overwriting coupling (not sums) also writes one of slots."""
        for other in self.couplings:
            overlap = sorted(slots & written_slots(other)) if isinstance(other, SlotSum) == sums else ()
            if overlap:
                target, slot = overlap[0]
                raise ValueError(f"coupling '{getattr(coupling, 'name', '')}' and coupling "
                                 f"'{getattr(other, 'name', '')}' both write slot '{slot}' of '{target}', one adding "
                                 'a contribution and one overwriting the slot; make both contributors or keep one')

    def prepare(self) -> list:
        """Cache dt_sync, validate strides and couplings, enable loss accounting read by couplings; returns (and keeps
        as prepare_warnings) the messages of _long_steps, _stride_cost_warnings and _resolve_couplings."""
        limits = {name: float(solver.dt_limit()) for name, solver in self.physics.items()}
        dt_sync = min(limits.values(), default=math.inf)
        if not dt_sync > 0:
            raise ValueError(f"dt_limit must be positive; got {limits}")
        self.long_step_warnings = self._long_steps(limits, dt_sync)
        self.prepare_warnings = (list(self.long_step_warnings.values()) + self._stride_cost_warnings(limits, dt_sync)
                                 + self._resolve_couplings())
        self._enable_loss_accounting()
        self._dt_sync = dt_sync
        driven = self._driven_names(limits)
        trailing = driven | {name for name, limit in limits.items()
                             if self.strides[name] > 1 and math.isfinite(limit)}
        self._schedule = tuple((solver, self.strides[name], self.strides[name] * dt_sync)
                               for name, solver in self.physics.items() if name not in trailing)
        self._trailing_schedule = tuple((name, solver, self.strides[name])
                                        for name, solver in self.physics.items() if name in trailing)
        for name in trailing:   # a solver attached mid-run covers from its first tick on
            self._covered_tick.setdefault(name, self.tick)
        self._coupling_schedule, self._closing = self._couplings_in_tick(trailing, driven)
        self._start_couplings = tuple(filter(None, map(self._start_transfer, self.couplings)))
        # solvers all at stride 1, no coupling and no trailing solver (time updates and dynamic materials are couplings
        # too): no per-tick work besides their steps, so advance_uncoupled lets each solver with advance_ticks take
        # whole chunks (the same ticks and clock); only worth it with at least one such solver
        uncoupled = (self._schedule and not self._coupling_schedule and not self._trailing_schedule
                     and all(stride == 1 for _, stride, _ in self._schedule))
        solvers = tuple(solver for solver, _, _ in self._schedule)
        self._hand_off = (solvers if uncoupled and any(callable(getattr(solver, 'advance_ticks', None))
                                                       for solver in solvers) else None)
        if self.switching is not None:
            self.switching.prepare(dt_sync)
        self._prepared = True
        return self.prepare_warnings

    def _long_steps(self, limits, dt_sync) -> dict:
        """{physics name: message} of the solvers whose every * dt_sync exceeds their dt_limit and that take it as one
        implicit step (PhysicsSolver.long_step); sub-stepping ones lose nothing, ValueError for the others (an explicit
        step above its stability limit)."""
        messages = {}
        for name, limit in limits.items():
            stride = self.strides[name]
            span = stride * dt_sync
            if limit >= span * (1.0 - 1e-9):
                continue
            long_step = getattr(self.physics[name], 'long_step', None)
            if long_step == ONE_LONG_STEP:
                messages[name] = (
                    f"physics '{name}' takes implicit steps of every * dt_sync = {stride} * {dt_sync:.4e} s = "
                    f"{span:.4e} s, longer than its time step {limit:.4e} s: stable, but its time error grows with the "
                    f"step and changes faster than {span:.4e} s are smeared or missed; lower every (1 keeps the time "
                    "step) or raise the time step")
            elif long_step != SUB_STEPS:
                raise ValueError(
                    f"physics '{name}' advances at most {limit:.4e} s per step, but every={stride} makes it cover "
                    f"{span:.4e} s per step; use every=1 for it (sync dt = {dt_sync:.4e} s)")
        return messages

    def _rate_terms(self, limits):
        """(coupling, term) of every coupling into one of the rate_slots of a time-stepping physics that hands over what
        another physics does during the same step: those without an initial transfer."""
        for coupling in self.couplings:
            for term in getattr(coupling, 'contributors', getattr(coupling, 'terms', (coupling,))):
                target = getattr(term, 'target', None)
                if (target is not None and math.isfinite(limits[target])
                        and not getattr(term, 'initial_transfer', False)
                        and getattr(term, 'target_input', None) in getattr(self.physics[target], 'rate_slots', ())
                        and any(name != target for name, _ in term.source_fields)):
                    yield coupling, term

    def _driven_names(self, limits) -> frozenset:
        """The time-stepping physics that a coupling heats or lights with what another physics does during the same step
        (_rate_terms). They step after it in the tick, so that no step misses its heat or carriers: the first one of a
        run has them, and none is left over at the end. Not for a rate averaged over a longer interval than their step:
        it is known too late for these steps in any order. Tells every solver its driven_slots."""
        driven = set()
        slots = {name: set() for name, solver in self.physics.items() if getattr(solver, 'rate_slots', ())}
        for coupling, term in self._rate_terms(limits):
            target = term.target
            slots[target].add(term.target_input)
            interval = max(int(coupling.every), *(self.strides[name] for name, _ in term.source_fields))
            if interval <= self.strides[target] or not any(math.isfinite(limits[name])
                                                           for name, _ in term.source_fields if name != target):
                driven.add(target)
        for name, filled in slots.items():
            self.physics[name].driven_slots = frozenset(filled)
        return frozenset(driven)

    def _driven_groups(self, driven) -> list:
        """The driven physics in the groups they step in, one after the other: each after those whose own step makes the
        rate it takes (light -> carriers -> heat). In a loop of them the first attached one goes first."""
        ahead = {name: set() for name in driven}
        for coupling in self.couplings:
            for target in self._rate_targets(coupling) & driven:
                ahead[target] |= {name for name, _ in coupling.source_fields if name in driven and name != target}
        groups, left = [], [name for name in self.physics if name in driven]
        while left:
            group = [name for name in left if ahead[name].isdisjoint(left)] or left[:1]
            groups.append(group)
            left = [name for name in left if name not in group]
        return groups

    def _couplings_in_tick(self, trailing, driven) -> tuple:
        """(_coupling_schedule, _closing): the order of the couplings and the trailing solvers after the steps of the
        other ones. A driven solver steps after the trailing ones and the couplings that fill its rate slots, before the
        couplings that read it and the trailing solvers of longer windows these feed; a chain of them in the order of
        _driven_groups. Entries (coupling, every, phase): apply on ticks with (tick + 1 - phase) % every == 0
        (_phase)."""
        groups = self._driven_groups(driven)
        group_of = {name: index for index, group in enumerate(groups) for name in group}
        late, parts = set(), {name: [] for name in ('before', *range(len(groups)), 'handing', 'after')}
        for coupling in self.couplings:
            late.update(name for name in written_physics(coupling, self.physics) & (trailing - driven)
                        if any(source in driven and self.strides[source] < self.strides[name]
                               for source, _ in coupling.source_fields))
        for coupling in self.couplings:
            sources = frozenset(name for name, _ in coupling.source_fields)
            drives = frozenset(term.target for term in getattr(coupling, 'terms', (coupling,))
                               if getattr(term, 'target', None) in driven) if sources else frozenset()
            if drives and sources & (driven - drives) and not self._rate_targets(coupling):
                place = 'after'   # the state of a driven physics, e.g. the temperature of a chip for its carriers
            elif drives and not getattr(coupling, 'time_dependent', False):
                place = min(group_of[name] for name in drives) if (sources - drives) & trailing else 'before'
            elif drives:   # an expression of t: the clock reads the start of the next step there
                place = 'after'
            elif sources & driven:
                place = 'handing' if written_physics(coupling, self.physics) & late else 'after'
            else:
                place = 'after' if self._follows_trailing(coupling, trailing) else 'before'
            parts[place].append((coupling, int(coupling.every), self._phase(coupling, trailing, drives)))
        steps = {name: (name, solver, stride, 0) for name, solver, stride in self._trailing_schedule}
        between = {place: [('', *entry) for entry in entries] for place, entries in parts.items()}
        closing = [step for name, step in steps.items() if name not in driven | late]
        for index, group in enumerate(groups):
            closing += [*between[index], *(steps[name] for name in group)]
        closing += [*between['handing'], *(step for name, step in steps.items() if name in late), *between['after']]
        return tuple(parts['before']), tuple(closing)

    def _rate_targets(self, coupling) -> frozenset:
        """The physics whose driven_slots (_driven_names) a coupling fills."""
        return frozenset(term.target for term in getattr(coupling, 'terms', (coupling,))
                         if hasattr(term, 'target') and getattr(term, 'target_input', None)
                         in getattr(self.physics[term.target], 'driven_slots', ()))

    def _follows_trailing(self, coupling, trailing) -> bool:
        """True for a coupling that runs right after a trailing solver steps: after_source_step reading one whose
        stride is its every, or a time update of one (TimeDependentUpdate: its value at the next window's start)."""
        every = int(coupling.every)
        if getattr(coupling, 'after_source_step', False):
            return any(name in trailing and self.strides[name] == every for name, _ in coupling.source_fields)
        target = getattr(coupling, 'target', None)
        return not coupling.source_fields and target in trailing and self.strides[target] == every

    def _phase(self, coupling, trailing, drives) -> int:
        """1 for a coupling that transfers on the first tick of its interval, right after its source stepped there
        (after_source_step, unless that source trails: it steps on the last one); also the heat or light of quasi-static
        physics into `drives`, driven solvers that step more often than it transfers: they would go without at the
        start."""
        every = int(coupling.every)
        sources = {name for name, _ in coupling.source_fields}
        if getattr(coupling, 'after_source_step', False):
            return int(not any(name in trailing and self.strides[name] == every for name in sources))
        return int(any(self.strides[name] < every for name in drives)
                   and not any(math.isfinite(self.physics[name].dt_limit()) for name in sources - drives))

    def _stride_cost_warnings(self, limits: dict, dt_sync: float) -> list:
        """Messages for strides that waste solves: a span below 1e-3 of the solver's finite dt_limit, or a solver
        with `solves_every_step` (steady heat: no dirty check) stepped more often than every _MIN_TICKS_PER_SOLVE."""
        if not math.isfinite(dt_sync):
            return []
        messages = []
        for name, limit in limits.items():
            stride = self.strides[name]
            span = stride * dt_sync
            if math.isfinite(limit) and span < 1e-3 * limit:
                messages.append(
                    f"physics '{name}' steps by every * dt_sync = {span:.4e} s, below 1e-3 of its dt_limit "
                    f"{limit:.4e} s, so it solves every {stride} tick(s) for little progress; raise every (at most "
                    f"{int(limit / dt_sync)}, a few hundred is usually enough; a coupling reading it, e.g. "
                    f"em_heat_joule, needs the same every)")
            elif (not math.isfinite(limit) and stride < self._MIN_TICKS_PER_SOLVE
                  and getattr(self.physics[name], 'solves_every_step', False)):
                messages.append(
                    f"physics '{name}' re-solves at every step and every={stride} runs it every {stride} tick(s) "
                    f"of dt_sync = {dt_sync:.4e} s; one solve costs far more than a tick: set every to a few "
                    f"hundred (e.g. one heat solve per em_heat_joule window, the coupling with the same every)")
        return messages

    def _resolve_couplings(self) -> list:
        """Raise for a coupling naming an unattached physics, set every=None to the largest stride of its physics;
        messages for a coupling reading LOSS_FIELDS whose every differs from its target's (window != solve)."""
        messages = []
        for coupling in self.couplings:
            label = coupling_label(coupling)
            sources = {physics_name for physics_name, _ in coupling.source_fields}
            targets = {term.target for term in getattr(coupling, 'terms', (coupling,)) if hasattr(term, 'target')}
            unknown = sorted((sources | targets) - set(self.physics))
            if unknown:
                raise ValueError(f"coupling '{label}' references unknown physics {unknown}; "
                                 f"attached: {list(self.physics)}")
            if getattr(coupling, 'every', 1) is None:
                if not sources | targets:
                    raise ValueError(f"coupling '{label}': every=None needs a source or target physics")
                coupling.every = max(self.strides[physics_name] for physics_name in sources | targets)
            every = getattr(coupling, 'every', None)
            loss_fields = sorted(field for _, field in coupling.source_fields if field in LOSS_FIELDS)
            for target in sorted(targets) if loss_fields and every is not None else ():
                if every != self.strides[target]:
                    messages.append(
                        f"coupling '{label}' reads {loss_fields} with every={every}, but its target '{target}' "
                        f"steps every {self.strides[target]} ticks: each transfer resets the absorbed-power window, "
                        f"so '{target}' gets a window that does not match its steps (CW: the {every}-tick J.E, not "
                        f"the mean; pass every=None or every={self.strides[target]})")
        return messages

    def _enable_loss_accounting(self):
        for coupling in self.couplings:
            for physics_name, field in coupling.source_fields:
                if field not in LOSS_FIELDS:
                    continue
                solver = self.physics[physics_name]   # attached: _resolve_couplings checked the names
                engine = getattr(solver, 'engine', solver)
                if not hasattr(engine, 'enable_q_accum'):
                    raise ValueError(f"coupling reads '{field}' from physics '{physics_name}', "
                                     f"which has no loss accounting (enable_q_accum)")
                engine.enable_q_accum = True

    @property
    def dt_sync(self) -> float:
        """min(dt_limit()) over the attached physics (inf when nothing steps in time)."""
        if self._prepared:
            return self._dt_sync
        return min((float(s.dt_limit()) for s in self.physics.values()), default=math.inf)

    # --- steps of another length (the stages of a time-dependent study) ---
    def step_change_refusal(self) -> str:
        """Why change_step cannot run ('' : it can): the first time-stepping physics whose step is fixed."""
        for name, solver in self.physics.items():
            if math.isfinite(solver.dt_limit()):
                reason = solver.time_step_refusal()
                if reason:
                    return f"physics '{name}' cannot change its time step during a run: {reason}"
        return ''

    @property
    def common_ticks(self) -> int:
        """Ticks after which every physics and coupling is due again: the ends of a stage lie on multiples of it."""
        return math.lcm(1, *self.strides.values(), *(int(coupling.every) for coupling in self.couplings))

    def change_step(self, dt_sync=None) -> None:
        """Steps of dt_sync [s] from now on: the dt_limit of every time-stepping physics scales with it, so the strides,
        the order and the ratio of two physics stay. Only at a multiple of common_ticks (no window is half full there)
        and where step_change_refusal is ''. None: back to the steps the physics were built with, after flush()."""
        if not self._prepared:
            self.prepare()
        own = self._own_steps or {name: float(solver.dt_limit()) for name, solver in self.physics.items()
                                  if math.isfinite(solver.dt_limit())}
        built = min(own.values(), default=math.inf)
        back = dt_sync is None
        dt_sync = built if back else float(dt_sync)
        if not (math.isfinite(dt_sync) and dt_sync > 0.0):
            raise ValueError(f'change_step needs a finite time step > 0, got {dt_sync}')
        if dt_sync == self._dt_sync:
            return
        refusal = self.step_change_refusal()
        if refusal:
            raise ValueError(refusal)
        if self.tick % self.common_ticks and not back:
            raise RuntimeError(f'the time step changes at tick {self.tick}, inside a window of {self.common_ticks} '
                               'ticks (every of the physics and couplings)')
        for name, step in own.items():
            self.physics[name].set_time_step(dt_sync * (step / built))
        self._own_steps = {} if dt_sync == built else own
        self._dt_sync = dt_sync
        self._schedule = tuple((solver, stride, stride * dt_sync) for solver, stride, _ in self._schedule)
        # a solver whose dt_limit has another bound beside its time_step must take longer steps in parts
        self._long_steps({name: float(solver.dt_limit()) for name, solver in self.physics.items()}, dt_sync)

    def advance(self, n_ticks: int, t_end: float = None, until=None) -> int:
        """Run up to n_ticks whole ticks (stopping once t >= t_end - dt_sync/2, or after the first tick at which
        until(), a host-only test, is True); returns ticks run."""
        if not self._prepared:
            self.prepare()
        dt_sync = self._dt_sync
        if not math.isfinite(dt_sync):
            raise ValueError("nothing steps in time (every physics has an infinite dt_limit); "
                             "use a stationary study")
        stop_time = math.inf if t_end is None else t_end - 0.5 * dt_sync
        if n_ticks > 0 and self.t < stop_time:
            starts_steady = self.tick == 0 and bool(self.steady_starters())
            if self.tick == 0 and (self._start_couplings or starts_steady) and not self._started:
                messages = self.start()   # a run starts (fresh, or after a clock reset): before any solver steps
                if starts_steady:   # a study solves such loops and reports itself
                    for message in messages:
                        warnings.warn(f'Initial state: {message}', RuntimeWarning, stacklevel=2)
            if starts_steady:
                self._leave_start()
            self._started = False
        # the same ticks as the loop below: t += dt_sync per tick
        if self._hand_off is not None and until is None and self.switching is None:
            return self.advance_uncoupled(self._hand_off, n_ticks, dt_sync, stop_time)
        self._realign_covered()
        times = LoopTimes([entry[:2] for entry in self._schedule] + [entry[1:] for entry in self._trailing_schedule],
                           [entry[:2] for entry in self._coupling_schedule]
                          + [entry[1:3] for entry in self._closing if not entry[0]])
        with times:
            n_done = (self._run_ticks if self.switching is None else self.switching.run_ticks)(
                n_ticks, dt_sync, stop_time, times, until)
            times.ticks(n_done)
        return n_done

    def tick_order(self, tick):
        """The actions of one tick in the order of _run_ticks (of ThresholdSwitching when it runs the ticks): yields
        (True, physics name) for a step, (False, coupling) for a transfer."""
        if self.switching is not None and self.switching.located:
            yield from self.switching.tick_order(tick)
            return
        for solver, stride, _ in self._schedule:
            if tick % stride == 0:
                yield True, solver.name
        for coupling, every, phase in self._coupling_schedule:
            if (tick + 1 - phase) % every == 0:
                yield False, coupling
        for name, item, every, phase in self._closing:
            if (tick + 1 - phase) % every == 0:
                yield bool(name), name or item

    def loop_delays(self) -> list:
        """loop_delays.LoopDelay of every coupling loop of this (prepared) time-stepped model; [] when nothing steps
        in time."""
        if not math.isfinite(self._dt_sync):
            return []
        return loop_delays(self.physics, self.strides, self.couplings, self.tick_order)

    def _run_ticks(self, n_ticks, dt_sync, stop_time, times, until=None):
        """The tick loop of advance; `times`: its LoopTimes. Returns the ticks run."""
        schedule = [(solver, stride, span, times.of(solver)) for solver, stride, span in self._schedule]
        coupling_schedule = [(*entry, times.of(entry[0])) for entry in self._coupling_schedule]
        closing = [(*entry, times.of(entry[1])) for entry in self._closing]
        physics = self.physics
        n_done = 0
        while n_done < n_ticks and self.t < stop_time:
            tick = self.tick
            t = self.t
            for solver, stride, span, timed in schedule:
                if tick % stride == 0:
                    with timed:
                        solver.step(t, span)
            # the clock moves first: a time-dependent update (t of materials / features) reads the next step's start
            self.t = t + dt_sync
            self.tick = tick + 1
            for coupling, every, phase, timed in coupling_schedule:
                if (tick + 1 - phase) % every == 0:
                    with timed:
                        coupling.apply(physics)
            for name, item, every, phase, timed in closing:   # window ends: step over it, then hand that state on
                if (tick + 1 - phase) % every == 0:
                    with timed:
                        if name:
                            self._step_trailing(name, item, t)
                        else:
                            item.apply(physics)
            n_done += 1
            if until is not None and until():
                break
        return n_done

    def advance_uncoupled(self, solvers, n_ticks, dt, stop_time=math.inf) -> int:
        """Up to n_ticks ticks of dt (while t < stop_time) for `solvers` at stride 1 without couplings: one with
        advance_ticks runs the whole chunk alone, the others share one tick loop in the given order (_step_ticks),
        because a feature may link two of them (structure_coupling: one system, stepped by whichever comes first).
        Then the clock and tick move; RuntimeError when two ran different chunks. Returns ticks run."""
        chunk = None
        ticked = [solver for solver in solvers if not callable(getattr(solver, 'advance_ticks', None))]
        for solver in solvers:
            if callable(getattr(solver, 'advance_ticks', None)):
                with LoopTimes([(solver, 1)]) as times:
                    ran = solver.advance_ticks(int(n_ticks), self.t, dt, stop_time)
                    times.ticks(ran[0])
            elif solver is ticked[0]:
                ran = self._step_ticks(ticked, int(n_ticks), self.t, dt, stop_time)
            else:   # stepped with the first one
                continue
            if chunk is not None and ran != chunk:
                raise RuntimeError(f'runner hand-off: {type(solver).__name__} ran (ticks, t) = {ran}, an earlier '
                                   f'solver {chunk} over the same chunk')
            chunk = ran
        if chunk is None:
            return 0
        n_done, self.t = chunk
        self.tick += n_done
        return n_done

    def start(self, show=False, solved=frozenset()) -> list:
        """Before tick 0 of a run: the state it starts from. Each physics in the order of what it reads (_start_order):
        a quasi-static one (dt_limit inf) solves at the start time, step(t, inf), which is its solve of tick 0 as well
        (its probes hold one sample at t, more only where a loop solves it again), a transient one makes its initial
        state (PhysicsSolver.solve_start; never step(t, inf), a steady solve for some), but only where a start transfer
        reads it or `show` asks for every state (a snapshot at the start) or it starts from its steady state
        (starts_steady); then the start transfers that now have all
        they read (_start_transfer: a staggered coupling otherwise transfers only after tick 0's steps). Nothing else
        flows back before tick 0 (heat and light reach a transient physics between the steps of tick 0, _driven_names,
        unless that starts from its steady state).
        Physics that read each other: one pass; the one that starts first reads the other as it was built, the run
        closes the loop over its first steps. solved: physics that hold their start state already, solved together with
        the couplings among them (study._solve_steady_start).
        Returns messages about such loops."""
        self._started = True
        self._just_after = None
        entries = [entry for entry in self._start_couplings if not (entry[2] | entry[3]) <= solved]
        read = frozenset().union(*(sources for _, _, sources, _ in entries))
        read |= frozenset(self.steady_starters())
        for name in solved:
            self._note_start(name)
        done, waiting, late, messages = set(), list(entries), {}, []
        for name in self._start_order(entries):
            if (show or name in read) and name not in solved:
                self._solve_start(name)
            done.add(name)
            held = []
            for entry in waiting:
                coupling, transfer, sources, targets = entry
                if not sources <= done:
                    held.append(entry)
                    continue
                with coupling_span(coupling):
                    transfer(self.physics)
                behind = sorted((targets & done) - sources - solved)
                if behind:
                    late.setdefault(tuple(behind), []).append(coupling_label(coupling))
            waiting = held
        for names, labels in late.items():
            for name in names:   # quasi-static: solved again at tick 0 anyway, from the same inputs
                if (show or name in read) and not math.isfinite(self.physics[name].dt_limit()):
                    self._solve_start(name)
            messages.append(f"{', '.join(names)} and what {'they read' if len(names) > 1 else 'it reads'} through "
                            f"{', '.join(labels)} depend on each other: the start state is one pass through this loop, "
                            'not its solution; the first steps of the run close it')
        return messages

    def _solve_start(self, name) -> None:
        solver = self.physics[name]
        with run_times.work(name):
            if not math.isfinite(solver.dt_limit()):
                solver.step(self.value_time, math.inf)
                self.solved.add(name)
                self._note_start(name)
            else:
                getattr(solver, 'solve_start', lambda t: None)(self.t)

    def _note_start(self, name) -> None:
        """Tick 0 need not repeat the solve of a quasi-static physics without a dirty check."""
        solver = self.physics[name]
        if not math.isfinite(solver.dt_limit()) and getattr(solver, 'solves_every_step', False):
            solver.solved_start = self.t

    @property
    def value_time(self) -> float:
        """The t of the values of time: the clock, and just after it (JUST_AFTER) at the start of a run whose steady
        start state is solved."""
        return self._just_after[1] if self._just_after is not None and self._just_after[0] == self.t else self.t

    def steady_starters(self) -> list:
        """The physics whose run starts from their steady state (PhysicsSolver.starts_steady)."""
        return [name for name, solver in self.physics.items() if getattr(solver, 'starts_steady', False)]

    def _start_part(self, coupling):
        """What of a coupling has a value before the first step: itself, some contributors of a SlotSum or None.
        Transferred: initial_transfer couplings (also the contributors of a SlotSum that have it), and into physics
        that solve their state at the start (quasi-static, or started from their steady state) everything that is known
        before the first step, i.e. no loss averaged over the steps of a source (LOSS_FIELDS): their state at the start
        follows from it."""
        def known(part):
            return not any(field in LOSS_FIELDS and math.isfinite(self.physics[name].dt_limit())
                           for name, field in part.source_fields)

        targets = self._start_targets(coupling)
        solved = bool(targets) and not any(
            math.isfinite(self.physics[name].dt_limit()) and not getattr(self.physics[name], 'starts_steady', False)
            for name in targets)
        if isinstance(coupling, SlotSum):
            return coupling.part(term for term in coupling.contributors if coupling.writes_index
                                 or term.initial_transfer or (solved and known(term)))
        return coupling if getattr(coupling, 'initial_transfer', False) or (solved and known(coupling)) else None

    def _start_transfer(self, coupling):
        """(coupling, transfer(physics), sources, targets) of a coupling that start() transfers, None for the others
        (_start_part). sources: the physics it reads, without its targets."""
        part = self._start_part(coupling)
        if part is None:
            return None
        targets = self._start_targets(coupling)
        sources = frozenset(name for name, _ in part.source_fields) - targets
        # a material update that holds the value of this state already (since the build) writes nothing
        transfer = part.apply if hasattr(part, 'start_targets') else part.apply_now
        return (coupling, transfer, sources, targets) if sources else None

    def steady_start_system(self) -> tuple:
        """(names, inputs, couplings) of the steady states a run starts from: the physics to solve together, i.e. the
        steady_starters and every quasi-static physics whose state reaches them; the other time-stepping physics these
        read, held in their initial state; the couplings (or parts of them, _start_part) among all of them."""
        names, inputs, parts = set(self.steady_starters()), set(), []
        for coupling in self.couplings:
            part = self._start_part(coupling)
            if part is not None:
                sources = frozenset(name for name, _ in part.source_fields)
                parts.append((part, sources, self.acts_on(coupling)))
        grown = bool(names)
        while grown:
            grown = False
            for _, sources, targets in parts:
                if targets & names:
                    for name in sources - names - inputs:
                        (inputs if math.isfinite(self.physics[name].dt_limit()) else names).add(name)
                        grown = True
        couplings = [part for part, sources, targets in parts if targets & names and sources <= names | inputs]
        return [name for name in self.physics if name in names], sorted(inputs), couplings

    def _leave_start(self) -> None:
        """Between the steady start state and the first step: the values of t just after the start (value_time), and
        what the quasi-static physics make of them for the physics that started steady. Without it a value that changes
        at the start would act one step late, or two through a coupled source."""
        self._just_after = (self.t, self.t + JUST_AFTER * self._dt_sync)
        timed = [coupling for coupling in self.couplings
                 if isinstance(coupling, TimeDependentUpdate) or getattr(coupling, 'time_dependent', False)]
        if not timed:
            return
        for coupling in timed:
            with coupling_span(coupling):
                coupling.apply_now(self.physics)
        names, _, couplings = self.steady_start_system()
        still = [name for name in self._start_order(self._start_couplings)
                 if name in names and not math.isfinite(self.physics[name].dt_limit())]
        for index, name in enumerate(still, start=1):
            self._solve_start(name)
            for coupling in couplings:
                sources = {source for source, _ in coupling.source_fields}
                if name in sources and sources.isdisjoint(still[index:]):
                    with coupling_span(coupling):
                        coupling.apply(self.physics)

    def _start_targets(self, coupling) -> frozenset:
        """The physics a coupling writes to; of a material update (start_targets) those that read its arrays."""
        find = getattr(coupling, 'start_targets', None)
        if find is not None:
            return find(self.physics)
        return frozenset(term.target for term in getattr(coupling, 'terms', (coupling,)) if hasattr(term, 'target'))

    def acts_on(self, coupling) -> frozenset:
        """The physics a coupling writes to or whose material it changes: _start_targets, and the source of a material
        update that only its own source reads (it has no start target)."""
        return self._start_targets(coupling) or frozenset(name for name, _ in coupling.source_fields)

    def _start_order(self, entries) -> list:
        """The physics in attachment order, each after the ones its start transfers read; in a loop of them the first
        attached one goes first."""
        ahead = {name: set() for name in self.physics}   # everything that has to start before it, indirectly too
        for _, _, sources, targets in entries:
            for name in targets:
                ahead[name] |= sources
        for middle in self.physics:
            for before in ahead.values():
                if middle in before:
                    before |= ahead[middle]
        order, left = [], list(self.physics)
        while left:
            name = next(name for name in left
                        if all(name in ahead[other] for other in ahead[name] & set(left) - {name}))
            order.append(name)
            left.remove(name)
        return order

    @staticmethod
    def _step_ticks(solvers, n_ticks, t, dt, stop_time):
        """The tick loop of the hand-off solvers without advance_ticks: step(t, dt) of each per tick while fewer than
        n_ticks ran and t < stop_time, t += dt; returns (ticks run, t after them)."""
        n_run = 0
        with LoopTimes([(solver, 1) for solver in solvers]) as times:
            schedule = [(solver, times.of(solver)) for solver in solvers]
            while n_run < n_ticks and t < stop_time:
                for solver, timed in schedule:
                    with timed:
                        solver.step(t, dt)
                t = t + dt
                n_run += 1
            times.ticks(n_run)
        return n_run, t

    def _step_trailing(self, name, solver, tick_start=None):
        """Step a trailing solver over the ticks since its last step (a whole window, or the rest of one), ending at
        the runner time. tick_start: the time the last of these ticks began (the start of a step of one tick)."""
        n_ticks = self.tick - self._covered_tick[name]
        if n_ticks > 0:
            start = tick_start if n_ticks == 1 and tick_start is not None else self.t - n_ticks * self._dt_sync
            solver.step(start, n_ticks * self._dt_sync)
            self._covered_tick[name] = self.tick

    def _realign_covered(self):
        """After a clock reset (Session.reset_run_records) a trailing solver covers from the start of its window."""
        for name, _, stride in self._trailing_schedule:
            if self._covered_tick[name] > self.tick:
                self._covered_tick[name] = self.tick - self.tick % stride

    def flushed_last(self, coupling) -> bool:
        """True for a coupling that flush() flushes after the last solves (its quasi-static target has solved then)."""
        return (bool(getattr(coupling, 'after_source_step', False))
                or not coupling.source_fields and any(entry[1] is coupling for entry in self._closing))

    def flush(self):
        """End of a time-dependent run: flush the couplings that feed their target's next step (em_heat_joule: the
        partial window, merged with the last full one for a quasi-static target), step each trailing solver over its
        partial window (those that take heat or carriers from another one after it, as in a tick), one step(t, inf) of
        each quasi-static physics, then flush the after_source_step ones (material updates, heat -> EM) and the time
        updates of trailing solvers so they carry the final state."""
        after_source = [coupling for coupling in self.couplings if self.flushed_last(coupling)]
        # what a trailing solver hands to one that steps after it: between their steps
        chained = [item for index, (name, item, _, _) in enumerate(self._closing)
                   if not name and item not in after_source
                   and self._rate_targets(item) & {later[0] for later in self._closing[index + 1:]}]
        for coupling in self.couplings:
            if coupling not in after_source and coupling not in chained:
                with coupling_span(coupling):
                    coupling.flush(self.physics)
        if self._prepared:
            self._realign_covered()
            for name, item, _, _ in self._closing:
                if name:
                    with run_times.work(name):
                        self._step_trailing(name, item)
                elif item in chained:
                    with coupling_span(item):
                        item.flush(self.physics)
        for name, solver in self.physics.items():
            if not math.isfinite(solver.dt_limit()):
                with run_times.work(name):
                    solver.step(self.t, math.inf)
        for coupling in after_source:
            with coupling_span(coupling):
                coupling.flush(self.physics)

    def rewind(self):
        """The clock back to 0 for a rerun of a kept build (the solvers reset their own records)."""
        self.t, self.tick, self._started, self._just_after = 0.0, 0, False, None
        self.solved.clear()

    def clear(self):
        """Drop every solver, stride, coupling and the cached schedule (e.g. when a Session closes)."""
        self.physics.clear()
        self.strides.clear()
        self.couplings.clear()
        self._schedule = ()
        self._coupling_schedule = ()
        self._trailing_schedule = ()
        self._closing = ()
        self._covered_tick.clear()
        self._hand_off = None
        self._start_couplings = ()
        self.switching = None
        self._prepared = False
        self._dt_sync = math.inf
