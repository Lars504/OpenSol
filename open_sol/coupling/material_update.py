"""DynamicMaterialUpdate (a state- or time-dependent material property rewritten into MaterialGrid arrays under a mask),
FieldLawInputs (the other fields and the time a field law solved inside its physics reads) and TimeDependentUpdate
(feature values of the runner time t)."""
import numpy as np

from ..core.backend import to_host
from .coupling_term import state_revisions


class DynamicMaterialUpdate:
    """Re-evaluates a state- or time-dependent material property and writes it into MaterialGrid arrays under a mask."""

    # a stationary loop that ends with this value far from the one its state asks for did not converge
    # (model/study.py _LoopBackCheck): a coefficient far off can leave the primary fields unchanged
    judged_at_convergence = True

    def __init__(self, materials, grid_properties: tuple, mask, evaluate, every: int = 1,
                 name: str = '', source_fields=frozenset(), time_dependent: bool = False, notify=None):
        if int(every) < 1:
            raise ValueError(f"DynamicMaterialUpdate every must be >= 1, got {every}")
        grid_properties = tuple(grid_properties)
        if not grid_properties:
            raise ValueError(f"DynamicMaterialUpdate '{name}' writes no material property")
        registered = materials.property_names()
        unknown = [prop for prop in grid_properties if prop not in registered]
        if unknown:
            raise AttributeError(f"DynamicMaterialUpdate '{name}': MaterialGrid has no properties "
                                 f"{unknown}; registered: {list(registered)}")
        self.materials = materials
        self.grid_properties = grid_properties
        self.mask = mask
        self.evaluate = evaluate
        self.every = int(every)
        self.name = name
        self.source_fields = frozenset(source_fields)
        self.time_dependent = bool(time_dependent)   # reads t: rewritten at every cadenced tick, sources clean or not
        self.notify = None if notify is None else frozenset(notify)   # physics told materials_changed (None: all)
        # reads physics with stride every: rewrite right after it steps; time only: before the next steps (the runner
        # clock already reads their start time)
        self.after_source_step = bool(self.source_fields)
        self.initial_transfer = bool(self.source_fields)   # the built value is that of the sources before they solved
        self._changed_names = frozenset(grid_properties)
        self._source_physics = tuple(sorted({physics_name for physics_name, _ in self.source_fields}))
        self._applied_revision = None   # source state_revisions at the last apply_now

    def start_targets(self, physics_by_name) -> frozenset:
        """The physics besides its sources that read its arrays by their material schema (runner.start: they start
        after the sources); all that are told of a change when no physics names them."""
        told = [name for name in physics_by_name if self.notify is None or name in self.notify]
        readers = frozenset(name for name in told if not self._changed_names.isdisjoint(
            getattr(physics_by_name[name], 'material_schema', None) or ()))
        return (readers or frozenset(told)) - frozenset(self._source_physics)

    def apply(self, physics_by_name: dict):
        """Cadenced update (the runner picks the ticks); skipped while no source physics solved / stepped since the
        last update (a clean quasi-static source), unless the property reads t."""
        revision = state_revisions(physics_by_name, self._source_physics)
        if self.time_dependent or revision is None or revision != self._applied_revision:
            self.apply_now(physics_by_name)

    def apply_now(self, physics_by_name: dict):
        """Evaluate, assign to every grid property under the mask, then notify every solver's materials_changed."""
        self._applied_revision = state_revisions(physics_by_name, self._source_physics)
        value = self.transfer_value(physics_by_name)
        if value is not None:
            self.write(physics_by_name, value)

    def transfer_value(self, physics_by_name: dict):
        """The value apply_now would assign (None = nothing); may be a live array: copy before keeping it."""
        return self.evaluate(physics_by_name)

    def value_at(self, time: float, physics_by_name: dict):
        """The value at `time` [s] with the present state (time_dependent updates), where the mask holds; nothing is
        assigned or checked against the allowed range."""
        value = self.evaluate(physics_by_name, time)
        return value if self.mask is None or not getattr(value, 'ndim', 0) else value[self.mask]

    def write(self, physics_by_name: dict, value):
        """Assign value to every grid property under the mask, then notify materials_changed of every solver (of the
        `notify` physics only: S7.2, those on this MaterialGrid's mesh). A value of state fields also goes to
        note_state_material of the solvers that judge how far it lags behind the state (time-stepping ones)."""
        for prop in self.grid_properties:
            self.materials.assign(prop, self.mask, value)
        for name, solver in physics_by_name.items():
            hook = getattr(solver, 'materials_changed', None)
            if hook is not None and (self.notify is None or name in self.notify):
                hook(self._changed_names)
                note = getattr(solver, 'note_state_material', None) if self.source_fields else None
                if note is not None:
                    note(self.name, self.grid_properties, self.mask)

    def flush(self, physics_by_name: dict):
        """End-of-run update (runner.flush) = apply_now; then the solvers judge the lag of their last step's value."""
        self.apply_now(physics_by_name)
        if self.source_fields:
            for solver in physics_by_name.values():
                judge = getattr(solver, 'judge_final_material', None)
                if judge is not None:
                    judge()


class FieldLawInputs:
    """Hands the other state fields and the time a field law reads (physics/potential/field_law.FieldLaw: a coefficient
    of the physics' own |E|, solved inside `target`) to the law and has the target solve again: a coupling into `target`
    from those physics. read(physics_by_name, time=None) -> float64 host rows (one per quantity, one column per law
    element; time [s]: that t instead of the clock's, asked of time_dependent ones only)."""

    judged_at_convergence = True

    def __init__(self, name: str, target: str, law, read, every: int = 1, source_fields=frozenset(),
                 time_dependent: bool = False):
        if int(every) < 1:
            raise ValueError(f"FieldLawInputs every must be >= 1, got {every}")
        self.name = name
        self.target = target
        self.law = law
        self.read = read
        self.every = int(every)
        self.source_fields = frozenset(source_fields)
        self.time_dependent = bool(time_dependent)
        self.initial_transfer = bool(self.source_fields)
        self.mask = None   # every value counts (a DynamicMaterialUpdate's mask picks the cells that do)
        self.after_source_step = bool(self.source_fields)
        self._source_physics = tuple(sorted({physics_name for physics_name, _ in self.source_fields}))
        self._applied_revision = None

    def start_targets(self, physics_by_name) -> frozenset:
        return frozenset({self.target})

    def apply(self, physics_by_name: dict):
        """Cadenced update, skipped while no source physics changed (unless the law reads t)."""
        revision = state_revisions(physics_by_name, self._source_physics)
        if self.time_dependent or revision is None or revision != self._applied_revision:
            self.apply_now(physics_by_name)

    def apply_now(self, physics_by_name: dict):
        self._applied_revision = state_revisions(physics_by_name, self._source_physics)
        self.write(physics_by_name, self.transfer_value(physics_by_name))

    def transfer_value(self, physics_by_name: dict):
        return self.read(physics_by_name)

    def value_at(self, time: float, physics_by_name: dict):
        """The law's value at `time` [s] and the present state and field of the target (time_dependent laws)."""
        field = np.asarray(to_host(physics_by_name[self.target].state()['E_abs']), dtype=np.float64).reshape(-1)
        return self.law.evaluate(field[self.law.elements], self.read(physics_by_name, time))

    def write(self, physics_by_name: dict, value):
        """Set the law's inputs (a copy); the target solves again when they changed."""
        value = np.array(value, dtype=np.float64)
        if self.law.inputs is None or not np.array_equal(value, self.law.inputs):
            self.law.set_inputs(value)
            physics_by_name[self.target].field_law_inputs_changed()

    def flush(self, physics_by_name: dict):
        """End-of-run update (runner.flush) = apply_now; then a time-stepping target judges the lag of its last step's
        inputs."""
        self.apply_now(physics_by_name)
        judge = getattr(physics_by_name[self.target], 'judge_final_material', None)
        if judge is not None and self.source_fields:
            judge()


class TimeDependentUpdate:
    """Feature value of time t: setter(value_at(t)) whenever the runner clock moved, before the target physics steps
    (every = its stride; the clock then reads the step start time; a strided transient target, stepped at its window's
    end, gets it right after that step: the next window's start). Coupling protocol, no source fields; the feature
    already set the value at the clock time of construction."""

    def __init__(self, name: str, target: str, value_at, setter, clock, every: int = 1):
        if int(every) < 1:
            raise ValueError(f"TimeDependentUpdate every must be >= 1, got {every}")
        self.name = name
        self.target = target              # physics whose feature this is (study code: a coupling target)
        self.feature_value = value_at     # t [s] -> float
        self.setter = setter              # float -> None, the feature's own update of its solver
        self.clock = clock                # its value_time [s] is the t of the values (the MultiphysicsRunner)
        self.every = int(every)
        self.after_source_step = False
        self.source_fields = frozenset()
        self._applied_time = float(clock.value_time)   # time of the last setter call

    def value_at(self, time: float, physics_by_name: dict) -> float:
        return self.feature_value(time)

    def apply(self, physics_by_name: dict):
        self.apply_now(physics_by_name)

    def apply_now(self, physics_by_name: dict):
        """setter(value at the clock time), skipped when the clock did not move since the last call."""
        time = float(self.clock.value_time)
        if time != self._applied_time:
            self._applied_time = time
            self.setter(self.feature_value(time))

    def flush(self, physics_by_name: dict):
        """End-of-run update (runner.flush) = apply_now: the value at the final time."""
        self.apply_now(physics_by_name)
