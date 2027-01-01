"""Threshold switches of a time run: a watched value turns a switch on and off, and the runner's tick is split at the
moment it reaches its level (feature threshold_switch, model.definition_switch)."""
import math

from .loop_delays import read_physics, written_physics

MOMENT_TOLERANCE = 1e-3          # a moment is found when the watched value is this share of its change over the step
#                                  from the level, so the moment is off by about this share of the step
MAX_RETAKES = 12                 # repeats of one step (a jump is bisected); the bracket's end is used after them
_MERGE = 1e-6                    # a share of the tick too short to step over
MAX_SWITCHINGS_PER_TICK = 6      # of one switch: more is chatter, not switching
LOGGED_SWITCHINGS = 6            # log lines per switch and run
_CHATTER_ADVICE = ('set the on and off levels further apart (hysteresis), or let the switch act once (latching)')


class StepMessages:
    """What a step that may be taken back has to say is held back: the reports of the ModelChecks of the solvers'
    domains, their runtime_warnings lists and their counts of unconverged solves. discard(): the step was taken back;
    release(): what is left belongs to steps that stay."""

    def __init__(self, solvers):
        self._solvers = tuple(solvers)
        checks = [getattr(getattr(solver, 'domain', None), 'model_check', None) for solver in self._solvers]
        self._checks = list({id(check): check for check in checks if check is not None}.values())
        self._logs = [(log, len(log)) for log in (vars(solver).get('runtime_warnings') for solver in self._solvers)
                      if log is not None]   # append-only lists; a property tells the state of the moment
        self._unconverged = [(solver, self._count(solver)) for solver in self._solvers
                             if hasattr(solver, 'n_unconverged')]
        for check in self._checks:
            check.hold()

    @staticmethod
    def _count(solver) -> int:
        return solver.n_unconverged - solver.n_unconverged_taken_back

    def discard(self) -> None:
        for check in self._checks:
            check.discard()
        for log, length in self._logs:
            del log[length:]
        for solver, count in self._unconverged:
            solver.n_unconverged_taken_back = solver.n_unconverged - count

    def release(self) -> None:
        for check in self._checks:
            check.release()


class ThresholdSwitch:
    """One switch: read() -> watched value (None: not solved yet), watched = names of the physics it depends on. With
    both levels it turns off at off_level and on at on_level, from the side the other one lies on; latching: it leaves
    its initial state once, at the one level given, rising or falling through it."""

    def __init__(self, name, label, read, watched, on_level, off_level, initially_on, latching=False, rising=True,
                 factors=(0.0, 1.0), unit=''):
        self.name, self.label, self.read, self.unit = name, label, read, unit
        self.watched = frozenset(watched)
        self.on_level, self.off_level = on_level, off_level
        self.initially_on = bool(initially_on)
        self.latching = bool(latching)
        self.rising = bool(rising)
        self.factors = tuple(float(factor) for factor in factors)   # (off, on)
        self.reset()

    def reset(self):
        """Back to the initial state, the records cleared."""
        self.on = self.initially_on
        self.start = None          # time the run began [s]
        self.end = None            # time reached [s]
        self.moments = []          # (time, on after it, watched value there)

    @property
    def factor(self) -> float:
        return self.factors[int(self.on)]

    def _next(self):
        """(level that ends the present state, +1 when the value rises to it / -1), None once latched."""
        level = self.off_level if self.on else self.on_level
        if self.latching:
            return None if self.on != self.initially_on else (level, 1.0 if self.rising else -1.0)
        other = self.on_level if self.on else self.off_level
        return level, 1.0 if level > other else -1.0

    def excess(self, value) -> float:
        """How far the value is past the level that ends the present state (negative: not reached)."""
        following = self._next()
        return -math.inf if following is None or value is None else following[1] * (value - following[0])

    def act(self, time, value):
        self.on = not self.on
        self.moments.append((float(time), self.on, value))


class ThresholdSwitching:
    """All switches of a run (MultiphysicsRunner.switching). `followers`: (switch names, physics names, refresh())
    of the values they change; `parameters`: the mapping that holds their factors; report(level, text).

    Located (every time-stepping physics steps at every tick and can repeat a step): a tick in which a watched value
    reaches its level is taken again up to that moment, the switch acts there, and the rest of the tick follows. The
    quasi-static physics and the couplings follow at the end of each step, so the watched value, the couplings and the
    next step see one state. A stepped physics that takes its inputs at the end of a step (`follows_inputs`: the
    nonlinear solids, whose history needs the time, a linear solid with inertia) steps after the others,
    on what they just reached; with the values of the step before, its answer would not depend on the length of the
    step.
    Otherwise the switches are judged at the end of the ticks at which every physics with a stride has stepped, and act
    from there on: late by up to that span (`delay_ticks`)."""

    def __init__(self, runner, switches, followers, parameters, report):
        self.runner = runner
        self.switches = tuple(switches)
        self.followers = tuple(followers)
        self.parameters = parameters
        self.report = report
        self.located = False
        self.refusal = ''            # why the moments are not located ('' : they are)
        self.delay_ticks = 0
        self.on_moment = None        # callback() at a moment inside a tick at which switches acted: model.run_extremes
        self.retakes = 0             # steps taken again so far (work counter)
        self.started_at = math.inf   # time the run began [s]
        self._started = False
        self._warned_short = set()

    # ---- set-up (runner.prepare) ----
    def prepare(self, dt_sync):
        """Decides where the switches act, and the order the quasi-static physics follow in."""
        physics, strides = self.runner.physics, self.runner.strides
        finite = {name: math.isfinite(solver.dt_limit()) for name, solver in physics.items()}
        still = [name for name in physics if not finite[name]]
        self._couplings = [(coupling, int(coupling.every), read_physics(coupling),
                            written_physics(coupling, physics)) for coupling in self.runner.couplings]
        self._still = [(name, physics[name], strides[name]) for name in self._solve_order(still)]
        led = [name for name in physics if finite[name] and getattr(physics[name], 'follows_inputs', False)]
        self._movers = [(name, solver) for name, solver in physics.items() if finite[name] and name not in led]
        self._led = []   # (name, solver, couplings that feed it from the physics that stepped before it)
        stepped = {name for name, _ in self._movers}
        for name in self._solve_order(led):
            feeding = [coupling for coupling, every, sources, targets in self._couplings
                       if every == 1 and name in targets and sources and sources <= stepped]
            self._led.append((name, physics[name], feeding))
            stepped.add(name)
        self._stepped = [*self._movers, *((name, solver) for name, solver, _ in self._led)]
        self._recorders = [term for coupling, *_ in self._couplings for term in getattr(coupling, 'terms', (coupling,))
                           if hasattr(term, 'restore_step')]   # couplings that remember their last transfer
        self._still_names = frozenset(still)
        # a watched value of the time-stepping physics alone is there right after their step
        self._follows = any(not switch.watched <= stepped for switch in self.switches)
        self.refusal = self._refusal()
        self.located = not self.refusal
        self._judged_ticks = math.lcm(1, *(strides[name] for name, _ in self._stepped))
        self.delay_ticks = 0 if self.located else self._judged_ticks

    def _solve_order(self, still):
        """The quasi-static physics, sources before the ones they feed (runner order inside a loop)."""
        feeds = {name: set() for name in still}   # name -> quasi-static physics that write its inputs
        for _, _, sources, targets in self._couplings:
            for name in targets & feeds.keys():
                feeds[name] |= (sources & feeds.keys()) - {name}
        order, waiting = [], list(still)
        while waiting:
            name = next((name for name in waiting if feeds[name].isdisjoint(waiting)), waiting[0])
            waiting.remove(name)
            order.append(name)
        return order

    def _refusal(self) -> str:
        strides = self.runner.strides
        repeated = list(self._stepped)
        if self._follows:
            repeated += [(name, solver) for name, solver, _ in self._still]
        for name, solver in repeated:
            if strides[name] > 1:
                return f"physics '{name}' steps every {strides[name]} time steps (every)"
            reason = getattr(solver, 'repeat_refusal', lambda: 'its solver cannot take a step back')()
            if reason:
                return f"physics '{name}': {reason}"
        if self._follows:
            slow = next((coupling for coupling, every, _, _ in self._couplings if every > 1), None)
            if slow is not None:
                return f"coupling '{getattr(slow, 'name', '')}' transfers every {slow.every} time steps"
        return ''

    def delay_text(self, dt_sync) -> str:
        """The warning of a run whose switches act late ('' : they act at the moment itself)."""
        if self.located:
            return ''
        names = ', '.join(f"'{switch.name}'" for switch in self.switches)
        return (f'threshold switch {names}: the moment of switching is not found inside a time step ({self.refusal}); '
                f'it acts at the end of the step in which the level is reached, up to {self.delay_ticks} time step(s) '
                f'= {self.delay_ticks * dt_sync:.4g} s late, and on and off times are multiples of that. Take a time '
                'step far below the on and off times')

    def tick_order(self, tick):
        """The actions of a located tick (runner.tick_order): steps, couplings, quasi-static solves and what they
        feed."""
        for name, _ in self._movers:
            yield True, name
        for name, _, feeding in self._led:
            for coupling in feeding:
                yield False, coupling
            yield True, name
        after = tick + 1
        due = [coupling for coupling, every, _, _ in self._couplings if after % every == 0]
        for coupling in due:
            yield False, coupling
        for name, _, stride in self._still:
            if after % stride == 0:
                yield True, name
                for coupling in due:
                    if name in read_physics(coupling):
                        yield False, coupling

    def reset(self):
        """A new run on the same solvers (Session.reset_run_records): every switch at its initial state."""
        self._started = False
        self._warned_short.clear()
        changed = {switch.name for switch in self.switches if switch.on != switch.initially_on}
        for switch in self.switches:
            switch.reset()
        self._refresh(changed)

    # ---- the tick loop (MultiphysicsRunner.advance) ----
    def run_ticks(self, n_ticks, dt_sync, stop_time, times, until=None) -> int:
        """Up to n_ticks ticks of dt_sync while t < stop_time; `times`: the LoopTimes of the chunk."""
        runner = self.runner
        self._times = times
        if not self._started:
            self._start()
        n_done = 0
        while n_done < n_ticks and runner.t < stop_time:
            if self.located:
                self._split_tick(dt_sync)
                n_done += 1
            else:
                wanted = min(n_ticks - n_done, self._judged_ticks - runner.tick % self._judged_ticks)
                ran = runner._run_ticks(wanted, dt_sync, stop_time, times, until)
                n_done += ran
                if runner.tick % self._judged_ticks == 0:
                    self._judge(runner.t, self._read())
            for switch in self.switches:
                switch.end = runner.t
            if until is not None and until():
                break
        return n_done

    def _start(self):
        """The start state: the quasi-static physics solved and handed on (located), and a switch whose value is
        already past its level acts at once."""
        self._started = True
        self._solved = set()
        time = self.started_at = self.runner.t
        for switch in self.switches:
            switch.start = switch.end = time
        if self.located:
            self._follow(time, whole=True)
        self._values = self._read()
        self._judge(time, self._values)

    def _read(self) -> list:
        values = []
        for switch in self.switches:
            value = switch.read()
            if value is not None and not math.isfinite(value):
                raise RuntimeError(f"threshold switch '{switch.name}': its watched value is {value} at t = "
                                   f'{self.runner.t:.6g} s')
            values.append(value)
        return values

    def _excesses(self, values) -> list:
        return [switch.excess(value) for switch, value in zip(self.switches, values)]

    def _take(self, begin, span, end, whole):
        """Every time-stepping physics over [begin, begin + span], the clock at `end` after it; the quasi-static ones
        too when a watched value needs them."""
        for _, solver in self._movers:
            with self._times.of(solver):
                solver.step(begin, span)
        self.runner.t = end
        for _, solver, feeding in self._led:
            for coupling in feeding:
                with self._times.of(coupling):
                    coupling.apply(self.runner.physics)
            with self._times.of(solver):
                solver.step(begin, span)
        if self._follows:
            self._follow(end, whole)

    def _follow(self, time, whole, again=False, changed=()):
        """The couplings and the quasi-static physics at the end of a step. whole: the end of a tick, where each is due
        by its stride; at a moment inside it those of every tick, and the physics in `changed` (their inputs were
        switched) with all they feed. again: after a step was taken back, whatever the state counters say."""
        physics, after = self.runner.physics, self.runner.tick
        changed = set(changed)

        def due(every):
            return after % every == 0 if whole else every == 1

        def transfer(coupling):
            with self._times.of(coupling):
                (coupling.apply_now if again else coupling.apply)(physics)

        for coupling, every, sources, _ in self._couplings:
            if due(every) and (sources & self._still_names) <= self._solved:
                transfer(coupling)
        for name, solver, stride in self._still:
            if not (due(stride) or name in changed or name not in self._solved):
                continue
            with self._times.of(solver):
                solver.step(time, 0.0)   # quasi-static: the state at `time`, solved when an input changed
            self._solved.add(name)
            for coupling, every, sources, targets in self._couplings:
                if name in sources and (sources & self._still_names) <= self._solved and (due(every)
                                                                                          or name in changed):
                    transfer(coupling)
                    if name in changed:
                        changed |= targets & self._still_names

    def _split_tick(self, dt):
        """One tick, split at every moment a switch acts."""
        runner = self.runner
        begin, tick_end = runner.t, runner.t + dt
        self._shortest = _MERGE * dt
        counts = dict.fromkeys(self.switches, 0)
        while True:
            begin = self._step_to_moment(begin, tick_end)
            whole = begin == tick_end
            if whole:
                runner.tick += 1
            acted = self._act(begin, self._values, self._near)
            self._count(acted, counts, begin)
            if not self._follows or acted:
                self._follow(begin, whole, changed=self._refresh({switch.name for switch in acted}))
            self._values = self._read()
            self._judge(begin, self._values, acted)
            if whole:
                return
            if self.on_moment is not None:
                self.on_moment()

    def _step_to_moment(self, begin, tick_end):
        """Steps from `begin` to the end of the tick, or to the first moment a switch reaches its level; returns the
        time reached (self._values: the watched values there, self._near: which switches are at their level). Only the
        step that stays says something."""
        self._messages = StepMessages(self.runner.physics.values())
        try:
            return self._located_step(begin, tick_end)
        finally:   # also of a step that fails
            self._messages.release()

    def _located_step(self, begin, tick_end):
        """_step_to_moment's search."""
        kept = [(item, item.step_state()) for item in (*(solver for _, solver in self._stepped), *self._recorders)]
        if self._follows:
            kept += [(solver, solver.step_state()) for _, solver, _ in self._still]
        span = tick_end - begin
        before, start_values = self._excesses(self._values), self._values
        self._take(begin, span, tick_end, False)
        self._values = self._read()
        after = self._excesses(self._values)
        crossing = [index for index, excess in enumerate(after) if excess >= 0.0]
        self._near = [excess >= 0.0 for excess in after]
        if not crossing or any(before[index] == -math.inf for index in crossing):   # none, or no value to start from
            self._accept(kept)
            return tick_end
        scales = {index: max(after[index] - before[index], 1e-300) for index in crossing}

        def measure(excesses):   # -1 ... 1, zero at the first level reached
            return max(excesses[index] / scale for index, scale in scales.items())

        low, at_low, high, at_high = 0.0, measure(before), span, measure(after)
        here, value = span, at_high
        last_side = 0
        for retake in range(MAX_RETAKES):
            if abs(value) <= MOMENT_TOLERANCE or high - low <= MOMENT_TOLERANCE * span:
                break
            if retake % 3 == 2:   # a jump or a bend: halve the bracket
                target = 0.5 * (low + high)
            else:
                target = low - at_low * (high - low) / (at_high - at_low)
            if target <= self._shortest:   # it is at the level already
                self._take_back(kept, begin)
                self._values, first = start_values, measure(before)
                self._near = [index in scales and excess / scales[index] >= 2.0 * first
                              for index, excess in enumerate(before)]
                return begin
            here = target
            value = self._retake(kept, begin, here, tick_end, measure)
            side = 1 if value >= 0.0 else -1
            if side > 0:
                high, at_high = here, value
                at_low *= 0.5 if last_side == side else 1.0
            else:
                low, at_low = here, value
                at_high *= 0.5 if last_side == side else 1.0
            last_side = side
        if abs(value) > MOMENT_TOLERANCE and here != high:   # a jump: the bracket is at most span / 2^(MAX_RETAKES / 3)
            here = high
            self._retake(kept, begin, here, tick_end, measure)
        excesses = self._excesses(self._values)
        self._near = [index in scales and excess >= -2.0 * MOMENT_TOLERANCE * scales[index] or excess >= 0.0
                      for index, excess in enumerate(excesses)]
        self._accept(kept)
        return self._end(begin, here, tick_end)

    def _accept(self, kept):
        states = {id(item): state for item, state in kept}
        for _, solver in self._stepped:
            solver.accept_step(states[id(solver)])

    def _end(self, begin, span, tick_end):
        """begin + span, or the end of the tick when hardly anything is left of it."""
        return tick_end if tick_end - begin - span <= self._shortest else begin + span

    def _take_back(self, kept, begin):
        """The state of `begin` again."""
        self.runner.t = begin
        for solver, state in kept:
            solver.restore_step(state)
        if self._follows:
            self._follow(begin, False, again=True)
        self._messages.discard()

    def _retake(self, kept, begin, span, tick_end, measure):
        self.retakes += 1
        self._take_back(kept, begin)
        self._take(begin, span, self._end(begin, span, tick_end), False)
        self._values = self._read()
        return measure(self._excesses(self._values))

    # ---- switching ----
    def _act(self, time, values, reached) -> list:
        """The switches that reached their level act; their factors are written."""
        acted = [switch for switch, there in zip(self.switches, reached) if there]
        for switch, value, there in zip(self.switches, values, reached):
            if there:
                switch.act(time, value)
                self._log(switch)
        return acted

    def _judge(self, time, values, acted=()):
        """At `time`, between steps: every switch past its level acts, and what it changes is solved and handed on,
        until none is (one switch can trip another). RuntimeError when one would act twice at the same time."""
        acted = set(acted)
        reached = [excess >= 0.0 for excess in self._excesses(values)]
        while any(reached):
            for switch, there in zip(self.switches, reached):
                if there and switch in acted:
                    raise RuntimeError(self._chatter_text(
                        switch, time, 'its own action moves the watched value past its other level at once, so it '
                                      'would switch back and forth without end'))
            acting = self._act(time, values, reached)
            acted.update(acting)
            self._propagate(time, self._refresh({switch.name for switch in acting}))
            values = self._values = self._read()
            reached = [excess >= 0.0 for excess in self._excesses(values)]

    def _refresh(self, names) -> frozenset:
        """Writes the factors of the switches `names` and has every value that uses them set again; returns the physics
        whose inputs changed."""
        for switch in self.switches:
            if switch.name in names:
                self.parameters[switch.name] = switch.factor
        changed = set()
        for used, physics_names, refresh in self.followers:
            if not used.isdisjoint(names):
                refresh()
                changed.update(physics_names)
        return frozenset(changed)

    def _propagate(self, time, changed):
        """What switched quasi-static physics now give is solved and handed on at once, so the next step of the
        time-stepping ones sees it."""
        if changed & self._still_names:
            self._follow(time, False, changed=changed)

    def _count(self, acted, counts, time):
        for switch in acted:
            counts[switch] += 1
            if counts[switch] > MAX_SWITCHINGS_PER_TICK:
                raise RuntimeError(self._chatter_text(
                    switch, time, f'it switched more than {MAX_SWITCHINGS_PER_TICK} times within one time step'))

    @staticmethod
    def _chatter_text(switch, time, what):
        return f"threshold switch '{switch.name}' chatters at t = {time:.6g} s: {what}; {_CHATTER_ADVICE}"

    def _log(self, switch):
        """The log line of the last switching (the first LOGGED_SWITCHINGS of a run), and one warning for a state
        shorter than a time step."""
        n_moments = len(switch.moments)
        time, on, value = switch.moments[-1]
        if n_moments <= LOGGED_SWITCHINGS:
            state = 'on' if on else 'off'
            text = f"threshold switch '{switch.name}': {state} at t = {time:.6g} s"
            if value is not None:
                text += f' ({switch.label} = {value:.6g})'
            if switch.latching:
                text += ', and stays so'
            elif n_moments == LOGGED_SWITCHINGS:
                text += '; further switchings are not logged (its result lists them)'
            self.report('info', text)
        dt = self.runner.dt_sync
        if n_moments > 1 and switch.name not in self._warned_short:
            lasted = time - switch.moments[-2][0]
            if lasted < dt * (1.0 - 1e-9) or (not self.located and lasted < 2.0 * self.delay_ticks * dt):
                self._warned_short.add(switch.name)
                self.report('warning', f"threshold switch '{switch.name}' was {'off' if on else 'on'} for only "
                                       f'{lasted:.4g} s, with time steps of {dt:.4g} s: the step is too long for its '
                                       'levels, so take a shorter time step, or ' + _CHATTER_ADVICE)
