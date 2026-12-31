"""How long news needs to go round a coupling loop of a time-stepped model, counted from the order in which the runner
steps the physics and applies the couplings (a coupling transfers after the steps, so a loop is explicit in time)."""
import math

INFO, WARNING = 'info', 'warning'
_MAX_START_TICKS = 5040   # starts tried per physics when the strides have no short common multiple


def written_physics(coupling, physics) -> frozenset:
    """Names of `physics` ({name: solver}) whose inputs a runner coupling writes: its targets; of a material update the
    physics on its mesh that read one of the arrays it writes."""
    targets = {term.target for term in getattr(coupling, 'terms', (coupling,)) if hasattr(term, 'target')}
    arrays = getattr(coupling, 'grid_properties', None)
    if arrays is not None:
        notify = getattr(coupling, 'notify', None)
        targets.update(name for name, solver in physics.items() if (notify is None or name in notify)
                       and not set(arrays).isdisjoint(getattr(solver, 'material_schema', ())))
    return frozenset(targets)


def read_physics(coupling) -> frozenset:
    """Names of the physics whose state a runner coupling reads."""
    return frozenset(name for name, _ in coupling.source_fields)


class LoopDelay:
    """One coupling loop: `path` its physics (first = last), `ticks` between a step of path[0] and its first step that
    sees the answer of the loop, `stride` the longest stride in it."""

    def __init__(self, path, ticks, stride):
        self.path, self.ticks, self.stride = path, ticks, stride

    @property
    def level(self):
        """None while the answer is there within one step of the slowest physics (no delay beyond the steps
        themselves), info for one step more, else warning."""
        if self.ticks <= self.stride:
            return None
        return INFO if self.ticks <= 2 * self.stride else WARNING

    def text(self, dt_sync) -> str:
        delay = self.ticks * dt_sync
        strides = (f' (the slowest physics of the loop steps every {self.stride} steps)' if self.stride > 1 else '')
        remedy = ('give the physics of the loop equal strides (every), then ' if self.level == WARNING else '')
        return (f"coupling loop {' -> '.join(self.path)}: couplings transfer after the steps, so a change of "
                f"'{self.path[0]}' comes back to it after {self.ticks} time steps = {delay:.4g} s{strides}. Whatever "
                f'changes within that time follows late and can oscillate or grow; {remedy}take a shorter time step '
                'until the result no longer changes')


def _loop_members(physics, couplings) -> list:
    """The sets of physics that reach each other through couplings (at least two physics each)."""
    follows = {name: set() for name in physics}
    for coupling in couplings:
        for source in read_physics(coupling) & follows.keys():
            follows[source] |= written_physics(coupling, physics)

    def reached(start):
        seen, waiting = set(), [start]
        while waiting:
            for name in follows[waiting.pop()] - seen:
                seen.add(name)
                waiting.append(name)
        return seen

    reach = {name: reached(name) for name in physics}
    loops, placed = [], set()
    for name in physics:
        if name in placed:
            continue
        members = {other for other in reach[name] if name in reach[other]} | {name}
        placed |= members
        if len(members) > 1:
            loops.append(members)
    return loops


def _way_back(start_name, start_tick, tick_order, members, wiring, last_tick):
    """(ticks, path) from a step of start_name at start_tick to its first step with an input the loop answered; None
    when nothing came back by last_tick."""
    state, inputs = {}, {}   # physics name -> path the news took to its solution / its inputs
    tick, started = start_tick, False
    while tick <= last_tick:
        for step, item in tick_order(tick):
            if step:
                if not started:
                    if item == start_name:
                        started, state[item] = True, (item,)   # what this step solved is the news
                elif item in inputs:
                    if item == start_name:
                        return tick - start_tick, inputs[item] + (item,)
                    state.setdefault(item, inputs[item] + (item,))
                continue
            for sources, targets, solves in wiring[id(item)]:
                if solves:   # the targets solve inside the transfer, on what the terms before this one handed over
                    for name in targets & inputs.keys():
                        state.setdefault(name, inputs[name] + (name,))
                    continue
                path = max((state[name] for name in sources & state.keys()), key=len, default=None)
                if path is None:
                    continue
                for name in targets & members:
                    if len(path) > 1 or name != start_name:   # its own feedback is no loop
                        inputs.setdefault(name, path)
        if not started:
            return None
        tick += 1
    return None


def loop_delays(physics, strides, couplings, tick_order) -> list:
    """[LoopDelay], one per group of physics coupled in a loop: the longest way back over its physics and their steps.
    tick_order(tick) yields the actions of a tick in their order: (True, physics name) for a step, (False, coupling)
    for a transfer. A member term with solves_target has its target solve again inside the transfer."""
    wiring = {id(coupling): [(read_physics(term), written_physics(term, physics),
                              bool(getattr(term, 'solves_target', False)))
                             for term in getattr(coupling, 'terms', (coupling,))] for coupling in couplings}
    delays = []
    for members in _loop_members(physics, couplings):
        stride = max(strides[name] for name in members)
        cycle = math.lcm(*(strides[name] for name in members), *(int(coupling.every) for coupling in couplings
                                                                 if read_physics(coupling) & members))
        horizon = 4 * len(members) * cycle
        worst = None
        for name in physics:
            if name not in members:
                continue
            for start in range(cycle, cycle + min(cycle, _MAX_START_TICKS)):
                way = _way_back(name, start, tick_order, members, wiring, start + horizon)
                if way is not None and (worst is None or way[0] > worst[0]):
                    worst = way
        if worst is not None:
            delays.append(LoopDelay(worst[1], worst[0], stride))
    return delays
