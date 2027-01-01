"""E13 additive source slots: SlotSum, the one writer of a (target, slot) that combines its contributor CouplingTerms,
and the helpers MultiphysicsRunner.add_coupling routes contributors with."""
from ..core.backend import array_module_of
from ..physics.em.index_reference import (INDEX_SLOTS, OFF_DIAGONAL_SLOT, index_shift_on_background,
                                          index_shift_to_permittivity, record_dispersive_reference_index,
                                          record_reference_index, reference_index, undamped_pole_omega)
from .coupling_term import CONTRIBUTIONS, _lookup

# window-averaged EM loss fields (the runner enables their loss accounting; their readers transfer on phase 0); ez
# jz_total is not one: it is stepped with any Drude pole, accounting or not
LOSS_FIELDS = frozenset({'q_accum', 'q_accum_time'})


class SlotSum:
    """Writer of `target_input` on `target` fed by contributor terms: each transfer refreshes their buffers and injects
    'sum' = their sum or 'index' = (n0 + sum dn)^2 (n0 of the component recorded right before its first write). On a
    frequency-domain target with undamped poles n0 holds their chi(omega), the slot gets background + (n0 + sum dn)^2 -
    n0^2, and a new omega of the target records n0 and transfers again (apply, follow_omega)."""

    def __init__(self, target: str, target_input: str, contribution: str):
        if contribution not in CONTRIBUTIONS:
            raise ValueError(f"SlotSum contribution must be one of {', '.join(CONTRIBUTIONS)}, got {contribution!r}")
        if contribution == 'index' and target_input not in INDEX_SLOTS:
            raise ValueError(f"slot '{target_input}' of '{target}' takes no 'index' contributions; index slots: "
                             f"{', '.join(INDEX_SLOTS)}")
        self.target = target
        self.target_input = target_input
        self.contribution = contribution
        self.contributors = ()
        self.every = None             # the contributors' shared every (None: runner.prepare resolves it)
        self._requested_every = None  # every as the contributors passed it (prepare may overwrite self.every)
        self.after_source_step = False
        self._phases = frozenset()    # the contributors' after_source_step values (one when one reads LOSS_FIELDS)
        self._reads_window = False    # a contributor reads LOSS_FIELDS
        self.source_fields = frozenset()
        self.name = f'{target}.{target_input}'
        self._total = None            # combined value buffer (several contributors: their sum; 'index': then eps)
        self._converted_writes = None   # 'index', one contributor: its buffer_writes when its buffer became eps
        self._reference_recorded = False
        self._reference_omega = None   # omega of the undamped poles counted in n0 (None: none counted)
        self._background = None        # then: float32 copy of the target's permittivity before the first write

    def add(self, term, every, after_source_step):
        """Append a contributor term with the every / after_source_step of the coupling that carried it (a
        CouplingGroup's); ValueError for another kind, slot or every, or for mixed phases when a contributor reads
        LOSS_FIELDS (the slot would move its loss window one tick late). after_source_step: any contributor's."""
        if (term.target, term.target_input) != (self.target, self.target_input):
            raise ValueError(f"coupling '{term.name}' writes '{term.target_input}' of '{term.target}', not "
                             f"'{self.target_input}' of '{self.target}'")
        if term.contribution != self.contribution:
            raise ValueError(f"coupling '{term.name}' contributes '{term.contribution}' to slot '{self.target_input}' "
                             f"of '{self.target}', but {self.name} contribute{'s' if len(self.contributors) == 1 else ''}"
                             f" '{self.contribution}': one slot combines one kind")
        if self.contributors and every != self._requested_every:
            raise ValueError(f"coupling '{term.name}' (every {every}) and {self.name} (every "
                             f"{self._requested_every}) contribute to slot '{self.target_input}' of '{self.target}': "
                             'contributors to one slot share one every')
        if self._converted_writes is not None:   # the lone contributor's buffer holds eps now, not its dn (_combine)
            raise ValueError(f"coupling '{term.name}' joins slot '{self.target_input}' of '{self.target}' after "
                             f'{self.name} transferred: add every contributor of a slot before its first transfer')
        phase = bool(after_source_step)
        reads_window = any(field in LOSS_FIELDS for _, field in term.source_fields)
        if len(self._phases | {phase}) > 1 and (reads_window or self._reads_window):
            after_source = term.name if phase else self.name
            raise ValueError(f"coupling '{term.name}' and {self.name} contribute to slot '{self.target_input}' of "
                             f"'{self.target}' on different phases, and one reads the window-averaged EM loss "
                             f"({', '.join(sorted(LOSS_FIELDS))}): the shared slot would transfer it right after its "
                             f"source steps, one tick into the next window. Give the source physics of '{after_source}' "
                             "an every other than the coupling's (e.g. 1: a quasi-static solver re-solves only when "
                             'its inputs change), so it transfers just before the target steps too')
        self._phases = self._phases | {phase}
        self._reads_window = self._reads_window or reads_window
        self._requested_every = self.every = every
        self.contributors += (term,)
        self.after_source_step = self.after_source_step or bool(after_source_step)
        self.source_fields = self.source_fields | term.source_fields
        self.name = ' + '.join(contributor.name or f'{contributor.source}.{contributor.source_field}'
                               for contributor in self.contributors)

    def apply(self, physics_by_name: dict):
        """Cadenced transfer: refresh the contributors whose source solved / stepped since their last transfer (those
        with data too when the target's omega moved n0), then inject; nothing when none did."""
        moved = self._reference_moved(physics_by_name)
        changed = [term for term in self.contributors
                   if term._source_changed(physics_by_name) or (moved and term.buffer is not None)]
        if changed:
            self._record_reference(physics_by_name)
            for term in changed:
                term.apply_now(physics_by_name)
            self._inject(physics_by_name)

    def apply_now(self, physics_by_name: dict):
        """Unconditional transfer: refresh every contributor, inject the combination."""
        self._refresh(physics_by_name, flush=False)
        self._inject(physics_by_name)

    @property
    def writes_index(self) -> bool:
        """The slot holds a permittivity (a diagonal one or its off-diagonal part), not a source."""
        return self.contribution == 'index' or self.target_input == OFF_DIAGONAL_SLOT

    def apply_terms(self, physics_by_name: dict, terms):
        """Refresh some of the contributors only, inject the combination (runner.start)."""
        self._record_reference(physics_by_name)
        for term in terms:
            term.apply_now(physics_by_name)
        self._inject(physics_by_name)

    def part(self, terms):
        """The coupling into this slot of some contributors only: itself when they are all, None without one."""
        terms = tuple(terms)
        if not terms:
            return None
        return self if len(terms) == len(self.contributors) else SlotSumPart(self, terms)

    def flush(self, physics_by_name: dict):
        """End-of-run transfer: every contributor's flush, then inject."""
        self._refresh(physics_by_name, flush=True)
        self._inject(physics_by_name)

    def follow_omega(self, physics_by_name: dict, omega):
        """Before the target solves at omega [rad/s]: with undamped poles in n0 recorded at another one, record n0 at it
        and transfer again (the sources stay as they are)."""
        if self._reference_moved(physics_by_name, omega):
            self._record_reference(physics_by_name, omega)
            for term in self.contributors:
                if term.buffer is not None:
                    term.apply_now(physics_by_name)
            self._inject(physics_by_name)

    def transfer_value(self, physics_by_name: dict, transform=None):
        """Refresh every contributor and return the combined slot value (transform unused; None while no contributor
        has data). A persistent buffer: copy before keeping it."""
        self._refresh(physics_by_name, flush=False)
        return self._combine(physics_by_name)

    def write(self, physics_by_name: dict, value):
        """Inject value into the target slot."""
        _lookup(physics_by_name, self.target, self).inject_source(self.target_input, value)

    def _refresh(self, physics_by_name, flush):
        self._record_reference(physics_by_name)
        for term in self.contributors:
            if flush:
                term.flush(physics_by_name)
            else:
                term.apply_now(physics_by_name)

    def _inject(self, physics_by_name):
        value = self._combine(physics_by_name)
        if value is not None:
            self.write(physics_by_name, value)

    def _pole_omega(self, physics_by_name, omega=None):
        """omega of the undamped poles this slot's n0 counts: `omega`, else the target's current one; None without them
        or for a slot no n0 enters."""
        if not self.writes_index:
            return None
        current = undamped_pole_omega(_lookup(physics_by_name, self.target, self))
        return current if current is None or omega is None else float(omega)

    def _reference_moved(self, physics_by_name, omega=None):
        """True when this slot has transferred with an n0 of undamped poles at another omega than the target's (or the
        given) one."""
        return self._reference_recorded and self._pole_omega(physics_by_name, omega) != self._reference_omega

    def _record_reference(self, physics_by_name, omega=None):
        """'index': snapshot n0 of the slot's component once, before this (its only) writer first rewrites it and
        before the contributors read it; with undamped poles again at every new omega (`omega`, else the target's).
        The off-diagonal 'sum' slot, whose contributors read the n0 its diagonal slots recorded before it, notes the
        omega only."""
        pole_omega = self._pole_omega(physics_by_name, omega)
        if self.contribution == 'index':
            solver = _lookup(physics_by_name, self.target, self)
            eps_name = INDEX_SLOTS[self.target_input][0]
            if not self._reference_recorded:
                record_reference_index(solver.domain.materials, (eps_name,))
                if pole_omega is not None:
                    self._background = getattr(solver.domain.materials, eps_name).copy()
            if pole_omega != self._reference_omega:
                record_dispersive_reference_index(solver, eps_name, self._background, pole_omega)
        self._reference_omega = pole_omega
        self._reference_recorded = True

    def _to_permittivity(self, physics_by_name, index_shift):
        """The summed dn buffer rewritten in place (elementwise: exact) as the slot's permittivity."""
        n0 = reference_index(_lookup(physics_by_name, self.target, self).domain.materials, self.target_input)
        if self._background is None:
            return index_shift_to_permittivity(n0, index_shift, index_shift)
        return index_shift_on_background(self._background, n0, index_shift, index_shift)

    def _combine(self, physics_by_name):
        """Combined slot value from the contributor buffers (no allocation after the first call); None without any.
        'index' writes eps = (n0 + sum dn)^2 over a scratch buffer, never a third array: with several contributors the
        sum buffer; with one its own buffer, which is refreshed right before every combine (apply / apply_now / flush
        / transfer_value) and written by nothing but the term, so its dn is not needed again; when the refresh wrote
        no new value (a transform returning None) the buffer already holds the eps of that dn. Every index slot copies
        the value it is given (inject_source docstrings), so the eps is never kept by reference."""
        buffers = [term.buffer for term in self.contributors if term.buffer is not None]
        if not buffers:
            return None
        total = buffers[0]
        xp = array_module_of(total)   # the run backend's module (numpy on the cpu)
        if self.contribution == 'index' and len(self.contributors) == 1:
            term = self.contributors[0]
            if term.buffer_writes != self._converted_writes:
                self._to_permittivity(physics_by_name, total)
                self._converted_writes = term.buffer_writes
            return total
        if len(buffers) > 1 or self.contribution == 'index':   # 'index': never convert a contributor's own dn
            if self._total is None:
                self._total = xp.empty_like(total)
            xp.copyto(self._total, total)
            for buffer in buffers[1:]:
                xp.add(self._total, buffer, out=self._total)
            total = self._total
        if self.contribution == 'sum':
            return total
        return self._to_permittivity(physics_by_name, total)


class SlotSumPart:
    """Some contributors of a SlotSum as one coupling: the start of a time run, when the others have no value yet
    (a loss averaged over steps that are still to come)."""

    def __init__(self, slot_sum, terms):
        self._sum, self._terms = slot_sum, terms
        self.target, self.name = slot_sum.target, slot_sum.name
        self.source_fields = frozenset().union(*(term.source_fields for term in terms))

    def apply_now(self, physics_by_name: dict):
        self._sum.apply_terms(physics_by_name, self._terms)

    apply = apply_now

    def transfer_value(self, physics_by_name: dict):
        self._sum._record_reference(physics_by_name)
        for term in self._terms:
            term.apply_now(physics_by_name)
        return self._sum._combine(physics_by_name)

    def write(self, physics_by_name: dict, value):
        self._sum.write(physics_by_name, value)


def slot_contributions(coupling):
    """[(term, every, after_source_step)] of the contributor terms a coupling carries (a contributor CouplingTerm, or
    a CouplingGroup of them with the group's every / after_source_step); [] for a plain coupling."""
    if isinstance(coupling, SlotSum):
        raise TypeError(f"SlotSum '{coupling.name}' is created by add_coupling from contributor terms; add those")
    terms = getattr(coupling, 'terms', None)
    if terms is None:
        if getattr(coupling, 'contribution', ''):
            return [(coupling, coupling.every, coupling.after_source_step)]
        return []
    contributors = [term for term in terms if getattr(term, 'contribution', '')]
    if not contributors:
        return []
    if len(contributors) != len(terms):
        raise ValueError(f"coupling group '{coupling.name}' mixes contributor and overwriting terms; add them as "
                         'separate couplings')
    return [(term, coupling.every, coupling.after_source_step) for term in terms]


def written_slots(coupling) -> frozenset:
    """(target, slot) pairs a coupling injects (CouplingTerm, CouplingGroup terms, SlotSum); empty for a
    DynamicMaterialUpdate."""
    parts = getattr(coupling, 'terms', (coupling,))
    return frozenset((part.target, part.target_input) for part in parts if hasattr(part, 'target_input'))
