"""Solve flow of a model (GUI Solvers > Show solve flow): its build and study steps in run order, the solver every
physics role resolves to and the memory / run-time estimate items each step books. CPU only, GUI-thread safe.

Steps (boxes) sit on rows (ROW_KINDS order) and over lanes: one lane slot per resolved solver role of a physics (at
least one), physics grouped by mesh, so a mesh / materials step spans its physics' lanes and the model / couplings /
output steps span every lane. A box is a place where something is done or held: a model without coupling nodes has
no couplings box, and a study step has none either. It is a FlowStage naming the boxes at work in it (the physics at
work in one row, their solver jobs in the row below: _study_steps' job classes), which carry its name as their
subtitle / 'Runs in' fact; a study step with no such box shows in the overview only. A physics has one set-up box in
the build (its solvers and itself created, its features applied: FlowStep.actions says what is done; the ledger's
stages of all of that, the 'kept' items held from the build on, its jobs' too, and its processor memory, which no
item dates) and a work box in the study, each of its jobs a box below that (study memory, run time, timers): a cost
sits where it happens. Estimate items are matched to steps by their labels
(meshing.estimate_memory / model.time_estimate prefixes: "[mesh '<m>': ]physics '<p>': ", "feature '<p>.<f>': ",
"model: ", "subpixel smoothing: ", "conformal boundaries: ", "grid transfer ", "snapshots on mesh '<m>': "). A
solver job's box holds what the job keeps in memory and the work done with it: time items by TimeItem.role (the job
whose recipe priced them), else by a seconds counter of the job ('solvers', physics, 'roles', role, ...: timed as the
job's work), never by a count counter (a physics' assembly may be counted by its job's factorisations); memory items
by the "solver '<role>': " tag after the physics prefix (core.memory_estimate.solver_item). A run phase is one
measured unit, so it is never split: a phase in which exactly one job has items sits whole at that job's work box
(the physics' own arrays of the phase labelled with the physics), any other phase at the physics' work box (job items
labelled with their job): place_memory. The physics' work box keeps the physics' own study arrays and work (operator
assembly, right-hand sides, field updates). A build time item 'build of <owner>' (time_estimate.BUILD_OWNER_PREFIX)
goes to the step of that owner's memory items (an unplaced owner: the model step). An item no rule places goes to the
'unplaced' step, never dropped: a new label prefix needs a rule in _memory_step / _time_step.

A box's memory figures are one basis, estimated and measured alike (FlowStep.pool_bytes / factor_bytes and their
measured_pool_bytes / reported_factor_bytes): the graphics card arrays at the step's peak (kept + study-long + the
largest run phase) and the direct-solver factors beside them, never a sum over phases or over card and processor.

Measured times of a run whose summary holds 'run_times' (core.run_times): every box has its own clock, so a box's time
is the sum of its phases (FlowStep.timed_phases), all boxes and the uncovered rest are the wall time, and nothing is
scaled (model.flow_times; the counts still come from the time_check). SolveFlow.run holds the record. The next
paragraph's times are those of a Build alone and of a summary written before the record.

Measured values (after a run of the same model): the build's memory ledger stages (BuildSummary gpu_breakdown /
stage_seconds, owners as model.builder tracks them) go to their step by owner (builder.build_step); the run summary's
time_check items to the time entry of the same label and its seconds groups to the step of their counter path
('study' = the untimed rest: place_study_rest). Times are the whole run's: a study repeated within the run
(sweep values, sectors, evaluations, levels: _repeat_noun) sums every pass, estimated (the whole-study estimates,
'<pass>: <label>' items: place_repeats) and measured (time_check '<pass>: <label>' items and 'runs', summary
build_stage_seconds_total), each pass kept as a part; memory stays one build (the last). The
build and output overhead items are measured as groups the same way (place_measured_overheads: ledger stage seconds
per mesh step and for the rest of the build; the run's wall time outside its builds and study). Memory items are only
measured per step, not one by one: the kept items by the ledger's pool change (a physics and its jobs together, in
the physics' set-up box), a run phase by the study's record of it at the one step holding the phase. The study's
pool high-water mark and the cuDSS factors are whole-model figures (SolveFlow.model_memory, never split over steps); the cuDSS bytes are cuDSS's
own plan figures, so they are 'reported', never shown as measured.

Solve methods (core.solve_method, MemoryEstimate.methods): the steps a physics' solve runs through, declared by its
memory estimator. place_methods joins each step with the entries booked above (memory by MemoryEntry.source, time by
the recipe label), giving SolveFlow.methods: per physics the steps, the lifetime of every object over them
(FlowMethod.held_bytes: what is in memory at the same time) and what no step names. They show in the physics' study
boxes; its set-up box says what the build fixes for the solve (SolveMethod.set_up)."""
import math
import re
from dataclasses import dataclass, fields, replace

from ..core.constants import TENSOR_MESH
from ..core.memory_estimate import EIGEN_SOLVE_PHASE, SELECT_RESONANCE_PHASE, SOLVER_ITEM_PREFIX, solver_item
from ..solvers.roles import BACKENDS, GRID_KINDS, PRECISIONS, SOLVER_ROLES, resolved_precision
from .builder import build_step
from .definition_helpers import (DISPERSION_SWEEP_FEATURES, MODAL_NONLINEARITY_FEATURES, PHYSICS_DRIVE_FEATURES,
                                 around_resonance, coupled_optical_name)
from .flow_times import counts_only, percent, place_run_times, rough_seconds, run_view, solver_counters
from .schema import (EIGENFREQUENCY_STUDY, ELECTROSTATIC_PULL_IN_STUDY, FREQUENCY_DOMAIN_STUDY,
                     FREQUENCY_RESPONSE_STUDY, LINEAR_BUCKLING_STUDY, LOAD_PATH_STUDY,
                     MESH_PARAMS, MODE_ANALYSIS_STUDY, NONLINEAR_STUDY, NONLINEAR_VIBRATION_STUDY, OPTIMIZATION_STUDY,
                     OPTOMECHANICS_STUDY, OPTOMECHANICAL_STUDIES, PERIODIC_STEADY_STATE_STUDY, PORT_SWEEP_STUDY,
                     QUANTUM_NOISE_STUDY,
                     STATIONARY_STUDY, THERMAL_NOISE_STUDY, TIME_DEPENDENT_STUDY, known_physics,
                     resolved_solvers, solver_backend, solver_grid)
from .time_estimate import BUILD_OWNER_PREFIX, estimation_runs, parameter_study_runs, study_counts
from .time_stages import common_ticks, planned_steps, stage_rows

# mesh kind -> its drop-down text ('Rectangular cells', ...)
_MESH_KIND_LABELS = dict(next(param.choice_labels for param in MESH_PARAMS if param.name == 'kind'))

# row kind -> row label; the boxes of the study's rows name their study step (SolveFlow.stages)
ROW_KINDS = {'model': 'Model', 'mesh': 'Meshes', 'materials': 'Materials', 'setup': 'Set-up', 'couplings': 'Couplings',
             'physics_work': 'Physics at work', 'solver': 'Solver jobs', 'output': 'Results', 'unplaced': 'Unplaced'}
_STUDY_ROW_KINDS = ('physics_work', 'solver')   # a row per use: one study step after the other
_STUDY_REST = 'study rest'   # _group_step target of the study seconds no solver timer covers (no step's)
# MemoryEntry.group -> heading of its block in the details panel's items table, in table order ({phase}: the
# entries' phase; phases never overlap, the estimate counts the largest)
MEMORY_GROUPS = {
    'kept': 'Graphics card, held from the build on',
    'run': 'Graphics card, allocated during the study and held to its end',
    'transient': "Graphics card, during phase '{phase}' only",
    'external': 'Graphics card, direct-solver factors held through the run',
    'external_transient': "Graphics card, direct-solver factors during phase '{phase}' only",
    'host': 'Processor memory',
}
_DEVICE_WORD = 'Graphics card'
NOT_COVERED_ROW = '  in no box: time the clocks do not cover'   # its row in SolveFlow.totals (flow_view marks it)


def memory_group_heading(group, phase, backend) -> str:
    """The MEMORY_GROUPS heading of a group (its phase filled in) as a run on `backend` reads it: on the cpu backend
    the 'device' arrays live in processor memory too, so no heading names the graphics card."""
    heading = MEMORY_GROUPS.get(group, group).format(phase=phase)
    if backend == 'cpu' and heading.startswith(_DEVICE_WORD):
        heading = 'Processor memory' + heading[len(_DEVICE_WORD):]
    return heading
# work counters of cuDSS's permanent device bytes (its plan figure of the kept factor): sparse_direct runtimes, the
# eigen solvers' private runtime (arpack_shift_invert _EIGEN_CUDSS_COUNTERS)
_CUDSS_PERMANENT_COUNTERS = ('cudss_permanent_bytes', 'eigen_permanent_bytes')
# TimeEntry.source -> where the item comes from
TIME_SOURCES = {'run': 'study work', 'build': 'build overhead (generic guess)', 'output': 'output overhead'}
_SOURCE_NOUNS = {'run': 'study', 'build': 'build', 'output': 'output'}   # place_repeats notes

# node names are identifiers (no quotes, no dots); the rest of a physics label: ': <item>' or ' (<reason>)'
_MESH_PREFIX = re.compile(r"^mesh '([^']+)': (.*)$", re.S)
_PHYSICS_PREFIX = re.compile(r"^physics '([^']+)'(.*)$", re.S)
_FEATURE_PREFIX = re.compile(r"^feature '([^'.]+)\.([^']+)': (.*)$", re.S)
_SNAPSHOT_PREFIX = re.compile(r"^snapshots on mesh '([^']+)': (.*)$", re.S)
_COUPLING_PREFIX = re.compile(r"^coupling '([^']+)'", re.S)
_MODEL_PREFIXES = ('model: ', 'subpixel smoothing: ', 'conformal boundaries: ')
# items of these prefixes naming a physics ("... '<physics>' ...": subpixel_geometry / boundary_locator) are that
# physics' arrays, allocated in its build stages (set_subpixel_smoothing, conformal faces in features / finalize)
_PER_PHYSICS_PREFIXES = ('subpixel smoothing: ', 'conformal boundaries: ')
_NAMED_PHYSICS = re.compile(r"'([^']+)'")
# a physics memory item a solver job holds (core.memory_estimate.SOLVER_ITEM_PREFIX after the physics prefix, or
# after the prefixes of the physics' own parts: nlfd's 'channel <name>: ')
_SOLVER_TAG = re.compile(r"^((?:[^':]+: )*)" + SOLVER_ITEM_PREFIX.format(role="([^']+)") + '(.*)$', re.S)
# MemoryEntry.source of a feature's item at its physics' boxes (_Builder._memory_step)
_FEATURE_SOURCE = re.compile(r'^feature [^:]+: ')
_OPTOMECHANICAL_FEATURE = 'optomechanical_coupling'   # = physics.mechanics.definition_optomechanics._FEATURE
_PHASE_GROUPS = ('transient', 'external_transient')   # MemoryEntry groups of run phases (measured whole)
# run phases the studies measure around their hook calls whatever the estimator books (core.memory_estimate)
_STUDY_PHASES = (EIGEN_SOLVE_PHASE, SELECT_RESONANCE_PHASE)
_FACTOR_GROUPS = ('external', 'external_transient')   # MemoryEntry groups of direct-solver factors outside the pool

_EXPLANATIONS = {
    'model': 'The model is checked, the parameters are evaluated, the geometry is resolved and the memory estimate '
             'is compared with the memory limits; then the build starts in the background.',
    'mesh': 'This mesh is built: the grid of rectangular cells with its absorbing layers and boundary padding, or '
            'the element mesh (the mesher runs unless an identical mesh is still kept from an earlier build).',
    'materials': 'The material values are written into the arrays of the physics on this mesh; arrays for materials '
                 'that change during the run, for data passed between coupled physics and for the treatment of '
                 'curved interfaces are allocated here.',
    'solver': "The solver of this job at work in the study step '{step}' (created in the set-up box of its "
              'physics): the memory it holds during the study (its factors, Krylov or Arnoldi vectors) and the work '
              'done with it (factorisations, solves, iterations), also work it does already during the build (a '
              'factorisation when the physics is finalized: the estimate does not separate it). A phase of the run in '
              'which this job is the only solver at work is listed here whole, with the arrays the physics itself '
              'holds meanwhile (labelled with the physics): the memory of a phase is measured as one.',
    'setup': 'Listed below: the arrays kept from the build on (those of the physics and of its solvers), its '
             'processor memory and, after a build, the time and memory each part of the set-up took. What is '
             'allocated and computed during the study is in the boxes of the study.',
    'physics_work': "{step}: {what} This box is the physics' own part of it: assembling its equations, right-hand "
                    'sides, field updates and post-processing, with the graphics card memory it allocates for that '
                    'during the study (released when a phase ends, or held to the end of the study). The estimate '
                    'lists this work here also where the code does part of it while the physics is built. Its solver '
                    'jobs are the boxes below; a phase of the run in which one solver job works is listed whole at '
                    'that job.',
    'couplings': 'The couplings are added, the run is prepared and temporary build data is released; the model is '
                 'then ready for the study.',
    'output': 'Snapshots of the stored fields, derived values and feature results are collected; a saved run writes '
              'summary.json and results.npz.',
    'unplaced': 'Estimate items and measured times this chart cannot assign to any step. They still count in the '
                'totals.',
}


@dataclass(frozen=True)
class MemoryEntry:
    """One memory estimate item of a step: group (MEMORY_GROUPS key), label without the step's prefix, bytes, run
    phase (transient groups) and source, the label as the estimator booked it (what a solve method's steps name)."""
    group: str
    label: str
    bytes: int
    phase: str = ''
    source: str = ''


@dataclass(frozen=True)
class TimeEntry:
    """One priced run-time item of a step: the TimeItem of one pass of the study (ops, unit, count kind), its label
    without the step's prefix, its source (TIME_SOURCES key), its guess seconds over the whole run (every sweep value,
    sector or evaluation), the parts of a repeated study ((repeat label, count, seconds) per pass; () when the study
    runs once) and, after a run, its measured record (a time_check item record; repeated: the passes' records summed,
    with 'measured_seconds' and 'repeats' (label, measured count, seconds))."""
    label: str
    item: object
    source: str
    seconds: float
    measured: dict | None = None
    repeats: tuple = ()

    @property
    def count(self) -> float:
        """Estimated units over the whole run (the repeats' sum, else the item's guess count)."""
        return sum(count for _label, count, _seconds in self.repeats) if self.repeats else self.item.counts()[1]

    @property
    def measured_count(self):
        return None if self.measured is None else self.measured.get('measured_count')

    @property
    def measured_seconds(self):
        """Measured count (else the predicted one) x the measured seconds per unit of its timer group (the group's
        measured / estimated ratio applied to the item: items are not timed one by one), summed over the repeats;
        None without a measurement."""
        if self.measured is None:
            return None
        if 'measured_seconds' in self.measured:
            return self.measured['measured_seconds']
        if self.measured.get('measured_seconds_per_unit') is None:
            return None
        count = self.measured.get('measured_count')
        count = self.measured.get('predicted_count', 0.0) if count is None else count
        return float(count) * float(self.measured['measured_seconds_per_unit'])


@dataclass(frozen=True)
class MeasuredStage:
    """One build memory-ledger stage of a step: owner, pool used-bytes change and wall seconds (None: not recorded)."""
    owner: str
    bytes: int | None = None
    seconds: float | None = None


@dataclass(frozen=True)
class FlowStep:
    """A box of the chart: row index, lane span [lane_start, lane_end), the steps it follows (arrows), title /
    subtitle / facts ((name, text)) / explanation, what is done in it in order (actions ((title, text)): a set-up
    box) and the estimate entries booked at it."""
    key: str
    kind: str
    row: int
    lane_start: float
    lane_end: float
    title: str
    subtitle: str = ''
    facts: tuple = ()
    explanation: str = ''
    after: tuple = ()
    memory: tuple = ()
    time: tuple = ()
    not_estimated: tuple = ()
    measured_stages: tuple = ()          # MeasuredStage of the build ledger
    measured_study_seconds: float | None = None   # time_check seconds groups booked here, whole run (None: none)
    measured_study_repeats: tuple = ()   # (repeat label, seconds) of those groups per pass of a repeated study
    timed_estimate_seconds: float | None = None   # those groups' estimate at the measured counts (time_check)
    measured_phases: tuple = ()          # (phase, summary phase_memory record) of the measured run phases it holds
    timed_phases: tuple = ()             # (phase name, its record in run_times steps[key]['phases']: core.run_times)
    shared_time: object = None           # flow_times.SharedTime of the loop that steps its physics with others
    device_peak_bytes: int | None = None   # most graphics card memory in use at once while the box worked (run_times)
    counters: tuple = ()                 # ((name, value), ...) its solver (its physics) kept of the run: flow_times
    reported_factors: tuple = ()         # cuDSS permanent bytes of each factor its physics' solvers keep (reported)
    study_rest: tuple | None = None      # the only physics' work box: _Builder.place_study_rest (untimed study time)
    actions: tuple = ()                  # a set-up box: _Builder.place_set_up_actions
    # teaching fields of the model-level boxes (model, mesh, materials, couplings, output; core.solve_method
    # docstring: TeX subset, (symbol, meaning) pairs, app_state.flow_diagrams spec): _MODEL_TEACHING
    equation: str = ''
    symbols: tuple = ()
    diagram: str = ''

    def measured_phase(self, phase):
        """The summary phase_memory record of run phase `phase` (MemoryEntry.phase) of this step, None when the run
        did not measure it."""
        return dict(self.measured_phases).get(phase)

    @property
    def kept_bytes(self) -> int:
        """Bytes of its 'kept' entries: what the build ledger's pool change of the step measures."""
        return sum(entry.bytes for entry in self.memory if entry.group == 'kept')

    def _largest_phase(self) -> tuple:
        """(pool bytes, factor bytes) of its run phase holding the most graphics card memory ((0, 0) without one):
        phases never overlap, so a peak counts one."""
        phases = {}
        for entry in self.memory:
            if entry.group in _PHASE_GROUPS:
                sizes = phases.setdefault(entry.phase, [0, 0])
                sizes[1 if entry.group == 'external_transient' else 0] += entry.bytes
        return tuple(max(phases.values(), key=sum, default=(0, 0)))

    @property
    def pool_bytes(self) -> int:
        """Graphics card arrays it holds at its peak: its kept and study-long entries + those of its largest phase."""
        return sum(entry.bytes for entry in self.memory if entry.group in ('kept', 'run')) + self._largest_phase()[0]

    @property
    def factor_bytes(self) -> int:
        """Direct-solver factors on the graphics card at its peak: the run-long ones + those of its largest phase."""
        return sum(entry.bytes for entry in self.memory if entry.group == 'external') + self._largest_phase()[1]

    @property
    def host_bytes(self) -> int:
        """Bytes of its processor memory entries."""
        return sum(entry.bytes for entry in self.memory if entry.group == 'host')

    @property
    def peak_bytes(self) -> int:
        """Memory it holds at its peak, graphics card and processor together (the size of its memory bar)."""
        return self.pool_bytes + self.factor_bytes + self.host_bytes

    @property
    def measured_bytes(self):
        """Pool used-bytes change of its build stages, None when no stage recorded one."""
        sizes = [stage.bytes for stage in self.measured_stages if stage.bytes is not None]
        return sum(sizes) if sizes else None

    @property
    def measured_pool_bytes(self):
        """Measured counterpart of pool_bytes: the pool change of its build stages + the largest measured run phase
        (study-long entries outside a phase are not measured per step); None when neither was measured."""
        phases = [int(record['measured_bytes']) for _phase, record in self.measured_phases]
        sizes = ([] if self.measured_bytes is None else [self.measured_bytes]) + ([max(phases)] if phases else [])
        return sum(sizes) if sizes else None

    @property
    def measured_basis_bytes(self):
        """The estimate of exactly what measured_pool_bytes measures (its kept entries when the build stages measured
        the pool, + its largest phase when a phase was measured: never the study-long 'run' entries, which no counter
        measures per step), None when nothing was measured: what a measured pool figure is compared with."""
        if self.measured_pool_bytes is None:
            return None
        return ((self.kept_bytes if self.measured_bytes is not None else 0)
                + (self._largest_phase()[0] if self.measured_phases else 0))

    @property
    def run_bytes(self) -> int:
        """Bytes of its study-long ('run') graphics card entries: in pool_bytes, measured by no counter per step."""
        return sum(entry.bytes for entry in self.memory if entry.group == 'run')

    @property
    def reported_factor_bytes(self):
        """cuDSS's own figure beside factor_bytes: the most its phase-bound factors took in a measured phase, else
        the factors its solvers keep (reported_factors); None when it books no factor or none was reported."""
        phases = {entry.phase for entry in self.memory if entry.group == 'external_transient'}
        if phases:   # run-long factors report in those phases too
            sizes = [int(record['reported_external_bytes']) for phase, record in self.measured_phases
                     if phase in phases]
            return max(sizes) if sizes else None
        if self.reported_factors and any(entry.group == 'external' for entry in self.memory):
            return sum(self.reported_factors)
        return None

    @property
    def measured_seconds(self):
        """Wall seconds of its phases (a run with run times); else of its build stages plus the study seconds booked here
        (its timers and, at the only physics' work box, the untimed rest of the study). None when nothing was measured;
        shared_time is not in it."""
        if self.timed_phases:
            return sum(record['seconds'] for _name, record in self.timed_phases)
        seconds = [stage.seconds for stage in self.measured_stages if stage.seconds is not None]
        if self.measured_study_seconds is not None:
            seconds.append(self.measured_study_seconds)
        if self.study_rest is not None:
            seconds.append(self.study_rest[0])
        return sum(seconds) if seconds else None

    @property
    def time_seconds(self) -> float:
        return sum(entry.seconds for entry in self.time)


@dataclass(frozen=True)
class ModelMemory:
    """A whole-model GPU memory figure, shown at the steps booking entries of its groups (MemoryEntry.group): title,
    source text, the model's estimate bytes and, after a run, measured bytes (the pool's own counters) or reported
    bytes (a library's figure, not measured by open_sol); None when absent."""
    groups: tuple
    title: str
    text: str
    estimated: int
    measured: int | None = None
    reported: int | None = None


@dataclass(frozen=True)
class FlowLoop:
    """A repetition around rows first_row..last_row (a sweep, refinement levels, parity sectors, an estimation)."""
    title: str
    text: str
    first_row: int
    last_row: int


@dataclass(frozen=True)
class FlowStage:
    """A step of the study, in the study module's own order. It has no box (nothing is done or held in it): it names
    the boxes at work in it (keys of physics work and solver job boxes, which carry its name; none: a step that only
    orders or collects, listed in the overview)."""
    title: str
    subtitle: str = ''
    explanation: str = ''
    facts: tuple = ()
    boxes: tuple = ()
    at_work: tuple = ()   # every box at work in it: its own boxes and those of its job classes placed in an earlier
                          # step (a step re-running solves: Flush, Feedback rounds); () : no box works in it


@dataclass(frozen=True)
class FlowLink:
    """An enabled coupling from the source physics to the target physics, drawn between their first solver jobs in
    the study (where the data passes), or their work boxes in the study when they have none (step keys)."""
    source: str
    target: str
    label: str


def bytes_at_once(entries) -> tuple:
    """(graphics card arrays, direct-solver factors, processor memory) bytes of the MemoryEntries of one method step;
    run phases never overlap, so of those the step runs through only the largest counts."""
    sizes, phases = [0, 0, 0], {}   # phases: phase -> [arrays, factors]
    for entry in entries:
        column = 2 if entry.group == 'host' else 1 if entry.group in _FACTOR_GROUPS else 0
        part = phases.setdefault(entry.phase, [0, 0]) if entry.group in _PHASE_GROUPS else sizes
        part[column] += entry.bytes
    arrays, factors = max(phases.values(), key=sum, default=(0, 0))
    return sizes[0] + arrays, sizes[1] + factors, sizes[2]


@dataclass(frozen=True)
class MethodObject:
    """A memory entry in a method's lifetime grid: the box (FlowStep key) booking it, the entry and the indices of the
    first and last method step it is held through (first -1: held from the build on); again: later steps that take the
    same memory once more (MethodStep.again)."""
    box: str
    entry: MemoryEntry
    first: int
    last: int
    again: tuple = ()

    def held_in(self, index) -> bool:
        """Whether it is in memory during step `index`."""
        return self.first <= index <= self.last or index in self.again


@dataclass(frozen=True)
class FlowMethodStep:
    """A core.solve_method.MethodStep in the chart: the box (FlowStep key) doing it, the objects it creates
    (MethodObject) and the run-time entries pricing its work ((box key, TimeEntry))."""
    step: object
    box: str
    creates: tuple = ()
    time: tuple = ()


@dataclass(frozen=True)
class FlowMethod:
    """The solve method of one physics (MemoryEstimate.methods) joined with the chart: the study boxes of the physics
    it is shown in (its work box and its jobs'), its steps, every object of the lifetime grid (those the steps create
    and the arrays held from the build) and what the physics' study boxes book that no step names (unclaimed memory
    entries and run-time entries, each (box key, entry)): a step list to complete, but for the memory of the
    physics' features (feature_memory), which a feature books itself and no step of the physics can name."""
    physics: str
    boxes: tuple
    steps: tuple
    objects: tuple
    unclaimed: tuple = ()
    unclaimed_time: tuple = ()
    equation: str = ''     # the SolveMethod's teaching fields: the equations the physics solves (core.solve_method)
    symbols: tuple = ()
    diagram: str = ''
    set_up: str = ''       # SolveMethod.set_up: what the build already fixes for the solve

    @property
    def feature_memory(self) -> tuple:
        """The unclaimed memory entries the physics' features book."""
        return tuple((box, entry) for box, entry in self.unclaimed if _FEATURE_SOURCE.match(entry.source))

    @property
    def stepless_memory(self) -> tuple:
        """The unclaimed memory entries of the physics itself: items its step list should name."""
        return tuple((box, entry) for box, entry in self.unclaimed if not _FEATURE_SOURCE.match(entry.source))

    def held_bytes(self, index) -> tuple:
        """(graphics card arrays, direct-solver factors, processor memory) bytes held during step `index`."""
        return bytes_at_once(held.entry for held in self.objects if held.held_in(index))

    def peak_step(self) -> int:
        """Index of the step holding the most memory: graphics card arrays and factors first, processor memory to
        break ties (the only memory of a model run on the processor)."""
        sizes = [self.held_bytes(index) for index in range(len(self.steps))]
        return max(range(len(sizes)), key=lambda index: (sizes[index][0] + sizes[index][1], sizes[index][2]),
                   default=0)

    def phase_checks(self) -> tuple:
        """((phase, bytes the estimate books for it, most its steps hold at once), ...) of every run phase the steps
        create graphics card arrays in: the estimate sums a phase's items, so it is high where the steps do not hold
        them together (unclaimed entries of the phase count in both figures)."""
        checks = []
        phases = dict.fromkeys(held.entry.phase for held in self.objects if held.entry.group == 'transient')
        for phase in phases:
            loose = sum(entry.bytes for _box, entry in self.unclaimed
                        if entry.group == 'transient' and entry.phase == phase)
            held = [held for held in self.objects if held.entry.group == 'transient' and held.entry.phase == phase]
            at_once = max((sum(item.entry.bytes for item in held if item.held_in(index))
                           for index in range(len(self.steps))), default=0)
            checks.append((phase, loose + sum(item.entry.bytes for item in held), loose + at_once))
        return tuple(checks)


@dataclass(frozen=True)
class SolveFlow:
    """The chart: steps, row labels (index = FlowStep.row), lane count, loops, coupling links, totals ((name,
    estimate text, measured text or None, reported text or None)), notes (missing estimates, resolution failures),
    whether measured values of a run were given, the whole-model GPU figures (ModelMemory) steps refer to, for a
    study repeated within the run the name of one pass ('sweep value', ...; '' when it runs once) and the pass labels
    (times are the whole run's, every pass summed), the solve methods of the physics that declare one, the study's
    steps (FlowStage) and the measured study time no solver timer covers (_Builder.place_study_rest; None before a
    run)."""
    steps: tuple
    rows: tuple
    lanes: float
    loops: tuple = ()
    links: tuple = ()
    totals: tuple = ()
    notes: tuple = ()
    backend: str = 'gpu'
    measured: bool = False
    model_memory: tuple = ()
    repeat_noun: str = ''
    repeat_labels: tuple = ()
    methods: tuple = ()
    stages: tuple = ()
    study_rest: tuple | None = None
    run: object = None        # flow_times.RunView of a run with run times: status, passes, wall time, memory, ...
    price_band: float = 1.0   # the factor either way the price of an estimate is good to (TimeEstimate.price_band)
    time_message: str = ''    # why there is no run-time estimate ('' with one)
    contexts: tuple = ()      # (('mesh:<m>' | 'physics:<p>', dict), ...): the model numbers of the teaching diagrams

    def context_of(self, key) -> dict:
        """The diagram context (app_state.flow_diagrams docstring) of a box: a physics' boxes (set-up, work, its
        solver jobs) that of the physics (a solver job after a run with its measured counts, solver_counts_context),
        a mesh / materials box that of its mesh, any other box that of the first mesh ({} without one)."""
        contexts = dict(self.contexts)
        kind, _, rest = key.partition(':')
        if kind in ('physics', 'work'):
            name = rest
        elif kind == 'solver':
            name = rest.rsplit(':', 1)[0]
        else:
            name = ''
        if key in contexts and kind == 'solver':   # a solver job with measured counts
            return contexts[key]
        if name and f'physics:{name}' in contexts:
            return contexts[f'physics:{name}']
        if kind in ('mesh', 'materials') and f'mesh:{rest}' in contexts:
            return contexts[f'mesh:{rest}']
        return next((context for owner, context in self.contexts if owner.startswith('mesh:')), {})

    def method_of(self, step):
        """The FlowMethod shown in the box `step` (a study box of its physics), None for any other box or when the
        physics declares no solve method."""
        return next((method for method in self.methods if step.key in method.boxes), None)

    def step(self, key):
        """The step `key`; KeyError when the chart has none."""
        for step in self.steps:
            if step.key == key:
                return step
        raise KeyError(f"solve flow has no step '{key}'")

    def largest_memory(self, count=8) -> list:
        """[(step, MemoryEntry)] of the `count` largest memory items of the chart, largest first."""
        entries = [(step, entry) for step in self.steps for entry in step.memory]
        return sorted(entries, key=lambda pair: -pair[1].bytes)[:count]


def solve_flow(spec, registry, parameters, meshes, memory=None, plain_roles=frozenset(), run_time=None,
               overheads=None, study_time=None, time_message='', build_record=None, study_summary=None,
               study_overheads=None) -> SolveFlow:
    """SolveFlow of the spec: meshes {used mesh name: estimate or None}; memory the (fitted) MemoryEstimate or None;
    plain_roles of meshing.fitted_memory_estimate; run_time the priced per_run TimeEstimate (counters kept: solver items
    go to their role; the items' ops and units) or None; overheads estimate_overheads(per_run=True) ({} / None without
    a profile); study_time / study_overheads the whole-study TimeEstimate / estimate_overheads (a repeated study: the
    entries' seconds over every pass); time_message why run_time is None. build_record (a BuildSummary or its dict)
    and study_summary (the run summary dict): measured values of a run of this same model (the caller checks that),
    None before a run."""
    backend = solver_backend(spec)
    notes = []
    builder = _Builder(spec, registry)
    builder.add_model_step()
    used = [mesh_spec.name for mesh_spec in spec.used_meshes()] if spec.physics else []
    lane = 0.0
    physics_lanes = {}
    for mesh_name in used:
        first = lane
        for physics_spec in spec.physics_on(mesh_name):
            roles, problem = _resolved_roles(spec, registry, physics_spec, parameters, plain_roles)
            if problem:
                notes.append(problem)
            width = float(max(len(roles), 1))
            physics_lanes[physics_spec.name] = (lane, lane + width, roles)
            lane += width
        if lane == first:
            lane += 1.0
        builder.add_mesh_steps(mesh_name, meshes.get(mesh_name), first, lane)
    lanes = max(lane, 1.0)
    builder.steps['model']['lane_end'] = lanes   # added before the lanes were known
    for mesh_name in used:
        for physics_spec in spec.physics_on(mesh_name):
            start, end, roles = physics_lanes[physics_spec.name]
            builder.add_physics_steps(physics_spec, mesh_name, start, end, roles, plain_roles)
    builder.add_couplings_step(lanes, [f"physics:{name}" for name in physics_lanes])
    builder.add_study_steps(parameters, run_time)
    builder.add_output_step(lanes)

    if memory is None:
        notes.append('Memory estimate not available (see the Validation tab): no step shows memory items.')
    else:
        builder.place_memory(memory)
    if run_time is None:
        notes.append(f'Run-time estimate not available: {time_message}' if time_message else
                     'Run-time estimate not available (see the Validation tab): no step shows time items.')
    else:
        builder.place_time(run_time.items, 'run')
        builder.place_not_estimated(run_time.not_estimated)
    for source in ('build', 'output'):
        estimate = (overheads or {}).get(source)
        if estimate is not None:
            builder.place_time(estimate.items, source)
            builder.place_not_estimated(estimate.not_estimated)
    noun = _repeat_noun(spec)
    if noun[0]:   # a repeated study: every time entry over the whole run, its passes as parts
        notes += builder.place_repeats(study_time, study_overheads, noun)
    measured = build_record is not None or study_summary is not None
    run = run_view(study_summary)
    if measured:
        notes += builder.place_measured(build_record, study_summary, used, noun, timed=run is not None)
        if run is None:
            notes += builder.place_measured_overheads(study_summary, bool(noun[0]))
        else:
            place_run_times(run, builder.steps, builder._target)
        notes += builder.place_measured_phases(study_summary)
        builder.place_reported_factors(study_summary)
        builder.place_counters(study_summary)
    study_rest = builder.place_study_rest() if measured and run is None else None
    methods = ()
    if memory is not None:   # last: it joins the entries the placements above booked
        methods, method_notes = builder.place_methods(memory)
        notes += method_notes
    builder.place_set_up_actions()
    builder.add_unplaced_step(lanes)
    if run_time is not None and run_time.guessed_meshes:
        notes.append(f'Sizes and times{run_time.guessed_mesh_text()}: they follow the real number once it is meshed.')
    if builder.bad_times:
        notes.append('Time items with a non-finite estimate (an estimate bug; counted as 0 s here): '
                     + '; '.join(builder.bad_times))
    def link_end(name):   # the data passes between the solves: the physics' first solver job, else its work box
        return next((key for (physics, _role), key in builder.solver_keys.items() if physics == name),
                    builder.work_keys[name])
    links = tuple(FlowLink(link_end(coupling.source), link_end(coupling.target), coupling.name)
                  for coupling in spec.couplings if coupling.enabled
                  and coupling.source in physics_lanes and coupling.target in physics_lanes)
    loops = _loops(spec, builder)
    totals = _totals(spec, backend, memory, run_time, overheads, study_time, build_record, study_summary,
                     study_overheads, noun, run)
    contexts = dict(builder.contexts)
    for name, (_start, _end, _roles) in physics_lanes.items():
        mesh_name = builder.mesh_of_physics.get(name)
        contexts[f'physics:{name}'] = physics_context(contexts.get(f'mesh:{mesh_name}', {}), builder.study_counts,
                                                      backend, builder.tolerances.get(name), study_summary, name)
        for (physics, role), key in builder.solver_keys.items():
            counts = solver_counts_context(study_summary, physics, role) if physics == name else {}
            if counts:
                contexts[key] = {**contexts[f'physics:{name}'], **counts}
    return SolveFlow(builder.finished_steps(), tuple(builder.rows), lanes, loops, links, totals, tuple(notes), backend,
                     measured, _model_memory(backend, memory, study_summary), noun[0], builder.repeat_labels, methods,
                     tuple(builder.stages), study_rest, run, 1.0 if run_time is None else run_time.price_band,
                     time_message if run_time is None else '', tuple(contexts.items()))


def op_text(op) -> str:
    """'Spmv(rows=1.2e+05, nnz=6e+05)' of a core.time_estimate op (non-default fields only), or '3 x <op>' of a
    (multiplicity, op) pair."""
    if isinstance(op, tuple) and len(op) == 2:
        return f'{op[0]:.4g} x {op_text(op[1])}'
    parts = []
    for field_info in fields(op):
        value = getattr(op, field_info.name)
        if value == field_info.default:
            continue
        parts.append(f'{field_info.name}={value:.4g}' if isinstance(value, float) else f'{field_info.name}={value}')
    return f"{type(op).__name__}({', '.join(parts)})"


# --- construction ---------------------------------------------------------------------------------------------------

class _Builder:
    """Mutable step table of solve_flow (rows appended in run order; estimate entries collected per step key)."""

    def __init__(self, spec, registry):
        self.spec = spec
        self.registry = registry
        self.rows = []          # row labels
        self.row_of_kind = {}   # first row of each kind
        self.steps = {}         # key -> dict of FlowStep fields (entries appended until finished_steps)
        self.order = []
        self.mesh_of_physics = {}
        self.solver_keys = {}   # (physics, role) -> its job's work step key (in the study)
        self.set_ups = {}       # physics -> what its set-up box does ('mesh', 'solvers', 'features': add_physics_steps)
        self.method_set_up = {}   # physics -> its solve method's set_up text (place_methods)
        self.job_of_key = {}    # work step key -> (physics, role)
        self.solver_types = {}  # (physics, role) -> the resolved SolverType (its setting labels: place_methods)
        self.has_run_time = False   # place_time booked the study's items (a method's work labels can be checked)
        self.work_keys = {}     # physics -> its work step key (in the study; every physics has one)
        self.pending_jobs = []  # solver job boxes (_add kwargs + 'physics', 'role'), placed in the study (add_study_steps)
        self.pending_work = []  # physics work boxes (_add kwargs + 'physics', 'roles'), placed in the study
        self.stages = []        # FlowStage per study step (add_study_steps)
        # the run's study seconds no solver timer covers (time_check group 'study'): _book_groups, place_study_rest
        self.study_rest = {'measured_study_seconds': None, 'timed_estimate_seconds': None,
                           'measured_study_repeats': []}
        self.build_tail = ('model',)    # the last boxes of the build (add_couplings_step): the study follows them
        self.study_tail = ('model',)    # the last study step, or the last boxes below it
        self.bad_times = []     # labels of time items whose seconds are not finite (an estimate bug)
        self.repeat_labels = ()   # pass labels of a repeated study (place_repeats, then the measured ones)
        self.contexts = {}        # 'mesh:<m>' / 'physics:<p>' -> diagram context (mesh_context, physics_context)
        self.tolerances = {}      # physics -> the tolerance of its first solver job that has one
        self.study_counts = None  # time_estimate.StudyCounts of the study (add_study_steps), None when unknown

    def _row(self, kind, label=None):
        if kind not in self.row_of_kind or kind in _STUDY_ROW_KINDS:
            self.row_of_kind.setdefault(kind, len(self.rows))
            self.rows.append(label or ROW_KINDS[kind])
            return len(self.rows) - 1
        return self.row_of_kind[kind]

    def _add(self, key, kind, row, lanes, title, subtitle='', facts=(), after=(), explanation=None):
        if key in self.steps:
            raise ValueError(f"solve flow: duplicate step '{key}'")
        self.steps[key] = {'key': key, 'kind': kind, 'row': row, 'lane_start': float(lanes[0]),
                           'lane_end': float(lanes[1]), 'title': title, 'subtitle': subtitle, 'facts': tuple(facts),
                           'explanation': _EXPLANATIONS.get(kind, '') if explanation is None else explanation,
                           'after': tuple(after), 'memory': [], 'time': [], 'not_estimated': [],
                           'measured_stages': [], 'measured_study_seconds': None, 'timed_estimate_seconds': None,
                           'measured_study_repeats': [], 'measured_phases': (), 'reported_factors': (),
                           'timed_phases': (), 'shared_time': None, 'device_peak_bytes': None, 'counters': (),
                           'study_rest': None, 'actions': (), **_MODEL_TEACHING.get(kind, _NO_TEACHING)}
        self.order.append(key)

    def finished_steps(self):
        return tuple(FlowStep(**{**self.steps[key], 'memory': tuple(self.steps[key]['memory']),
                                 'time': tuple(self.steps[key]['time']),
                                 'not_estimated': tuple(self.steps[key]['not_estimated']),
                                 'measured_stages': tuple(self.steps[key]['measured_stages']),
                                 'measured_study_repeats': tuple(self.steps[key]['measured_study_repeats'])})
                     for key in self.order)

    # steps

    def add_model_step(self):
        spec = self.spec
        facts = [('Physics', ', '.join(f'{physics.name} ({self._physics_label(physics)})' for physics in spec.physics)
                  or 'none'),
                 ('Parameters', str(len(spec.parameters))), ('Geometry objects', str(len(spec.geometry))),
                 ('Run on', BACKENDS.get(solver_backend(spec), solver_backend(spec)))]
        dimensions = getattr(spec, 'dimensions', None)
        subtitle = f'{dimensions}D model' if dimensions else ''
        self._add('model', 'model', self._row('model'), (0.0, 1.0), 'Check and prepare the model', subtitle, facts)
        if solver_backend(spec) == 'cpu':
            self.steps['model']['equation'] = r'\text{memory the run needs} \le \text{free main memory}'

    def add_mesh_steps(self, mesh_name, estimate, start, end):
        mesh_spec = next((mesh for mesh in self.spec.meshes if mesh.name == mesh_name), None)
        kind = getattr(mesh_spec, 'kind', TENSOR_MESH)
        facts = [('Kind', _MESH_KIND_LABELS.get(kind, str(kind)))] + _mesh_facts(estimate)
        users = [physics.name for physics in self.spec.physics_on(mesh_name)]
        facts.append(('Used by', ', '.join(users) or 'nothing'))
        self._add(f'mesh:{mesh_name}', 'mesh', self._row('mesh'), (start, end), f"Mesh '{mesh_name}'",
                  _mesh_subtitle(kind, estimate), facts, after=('model',))
        self.steps[f'mesh:{mesh_name}'].update(_mesh_teaching(kind, self.spec.dimensions))
        self._add(f'materials:{mesh_name}', 'materials', self._row('materials'), (start, end),
                  f"Materials on '{mesh_name}'", f'{len(self.spec.materials)} materials', after=(f'mesh:{mesh_name}',))
        if kind != TENSOR_MESH:
            self.steps[f'materials:{mesh_name}'].update(_ELEMENT_MATERIALS_TEACHING)
        self.contexts[f'mesh:{mesh_name}'] = mesh_context(estimate, self.spec.dimensions)

    def add_physics_steps(self, physics_spec, mesh_name, start, end, roles, plain_roles):
        name = physics_spec.name
        self.mesh_of_physics[name] = mesh_name
        chosen = []   # '<job>: <solver> (<chosen by>)' per solver job, for the set-up box
        for index, (role, resolved) in enumerate(roles.items()):
            key = f'solver:{name}:{role}'
            self.solver_keys[(name, role)] = key
            self.job_of_key[key] = (name, role)
            solver_type = resolved.solver_type
            self.solver_types[(name, role)] = solver_type
            precision = resolved_precision(solver_type, resolved.values)
            tolerance = resolved.values.get('tolerance')
            if isinstance(tolerance, (int, float)) and not isinstance(tolerance, bool) and 0.0 < tolerance < 1.0:
                self.tolerances.setdefault(name, float(tolerance))
            grid = solver_grid(self.spec, physics_spec)
            chosen_by = f"solver node '{resolved.node}'" if resolved.node else 'Automatic'
            chosen.append(f'{SOLVER_ROLES.get(role, role)}: {solver_type.label} ({chosen_by})')
            facts = [('Physics', name), ('Job', SOLVER_ROLES.get(role, role)), ('Chosen by', chosen_by),
                     ('Solver type', f'{solver_type.label} ({solver_type.name})'),
                     ('Precision', PRECISIONS.get(precision, precision)),
                     ('Run on', BACKENDS.get(solver_backend(self.spec), solver_backend(self.spec))),
                     ('Grid', GRID_KINDS.get(grid, grid))]
            if (name, role) in plain_roles:
                facts.append(('Note', "the direct solver's stored factors for this study do not fit in memory, so "
                                      'the Automatic solver of the other studies runs instead'))
            facts += _settings_facts(solver_type, resolved.values)
            subtitle = f"{name} · {SOLVER_ROLES.get(role, role).lower()}" + ('' if resolved.node else ' · Automatic')
            self.pending_jobs.append({'key': key, 'physics': physics_spec, 'role': role,
                                      'lanes': (start + index, start + index + 1),
                                      'title': solver_type.label, 'subtitle': subtitle, 'facts': facts})
        physics_type = self._physics_type(physics_spec)
        features = [feature for feature in physics_spec.features if feature.enabled]
        feature_texts = [f'{feature.name} ({_feature_label(physics_type, feature)})' for feature in features]
        facts = [('Type', self._physics_label(physics_spec)), ('Mesh', mesh_name),
                 ('Steps', f'every {physics_spec.every} time steps') if physics_spec.every not in (1, None) else
                 ('Steps', 'every time step'),
                 ('Solvers', '; '.join(chosen) or 'none'), ('Features', ', '.join(feature_texts) or 'none')]
        disabled = [feature.name for feature in physics_spec.features if not feature.enabled]
        if disabled:
            facts.append(('Disabled features', ', '.join(disabled)))
        background = ([] if self.spec.study.solves(name) else
                      [('Study role', 'background physics (not in the solved physics list)')])
        # one set-up box per physics: its solvers are created, then the physics itself, then its features apply
        subtitle = ' · '.join([self._physics_label(physics_spec), _counted(len(features), 'feature')]
                              + ([_counted(len(chosen), 'solver')] if chosen else []))
        self._add(f'physics:{name}', 'setup', self._row('setup'), (start, end), f"Set-up of '{name}'", subtitle,
                  facts + background, after=(f'materials:{mesh_name}',))
        self.set_ups[name] = {'mesh': mesh_name, 'solvers': chosen, 'features': feature_texts}
        self.pending_work.append({'physics': physics_spec, 'roles': tuple(roles), 'lanes': (start, end),
                                  'facts': [('Physics', name), ('Type', self._physics_label(physics_spec)),
                                            ('Solver jobs', ', '.join(SOLVER_ROLES.get(role, role) for role in roles)
                                             or 'none')] + background})

    def add_couplings_step(self, lanes, physics_keys):
        """The couplings box, only for a model with coupling nodes (a box is a place where something is done or
        held); build_tail: the last boxes of the build, which the study follows."""
        self.build_tail = self.study_tail = tuple(physics_keys) or ('model',)
        if not self.spec.couplings:
            return
        couplings = [coupling for coupling in self.spec.couplings if coupling.enabled]
        facts = [(coupling.name, f'{coupling.source} -> {coupling.target} ({coupling.type})') for coupling in couplings]
        disabled = [coupling.name for coupling in self.spec.couplings if not coupling.enabled]
        if disabled:
            facts.append(('Disabled', ', '.join(disabled)))
        self._add('couplings', 'couplings', self._row('couplings'), (0.0, lanes),
                  'Couplings and run set-up', f'{len(couplings)} couplings' if couplings else 'no couplings',
                  facts, after=self.build_tail)
        self.build_tail = self.study_tail = ('couplings',)

    def add_study_steps(self, parameters, run_time):
        spec = self.spec
        try:
            study_type = self.registry.study_type(spec.study.type)
            counts = study_counts(spec, parameters, self.registry)
        except (KeyError, ValueError, TypeError) as exc:   # unknown type / bad settings: validation reports them
            study_type, counts, problem = None, None, str(exc)
        else:
            problem = ''
        self.study_counts = counts
        label = study_type.label if study_type is not None else str(spec.study.type)
        count_facts = [(name, f'{value:.6g}' if isinstance(value, float) else str(value))
                       for name, value in sorted((counts.counts if counts is not None else {}).items())]
        steps = _study_steps(spec, study_type, counts, run_time, self.registry)
        if problem:
            steps = [(label, '', f'The study cannot be described: {problem}', [], _ALL_JOBS)]
        # each solver job below the step that runs it (the first step running its class; else the first step running
        # the solved physics' jobs, else the last step); each physics' work box in a row between that step and the
        # jobs, at the first step one of its jobs runs in (without jobs: where a job of its own would)
        fallback = next((index for index, step in enumerate(steps) if 'solve' in step[4]), len(steps) - 1)
        background_step = any(step is _BACKGROUND for step in steps)

        def step_index(physics_spec, role):
            job_class = self._job_class(physics_spec, role, study_type, background_step)
            return next((index for index, step in enumerate(steps) if job_class in step[4]), fallback)
        jobs_at, work_at = {}, {}
        classes = {}   # job key -> its job class, work key -> its jobs' classes (FlowStage.at_work)
        for job in self.pending_jobs:
            jobs_at.setdefault(step_index(job['physics'], job['role']), []).append(job)
            job_class = self._job_class(job['physics'], job['role'], study_type, background_step)
            classes[job['key']] = {job_class}
            classes.setdefault(f"work:{job['physics'].name}", set()).add(job_class)
        for work in self.pending_work:
            if not work['roles']:   # a physics without jobs: where a job of its own would work
                classes.setdefault(f"work:{work['physics'].name}", set()).add(
                    self._job_class(work['physics'], '', study_type, background_step))
        for work in self.pending_work:
            indices = [step_index(work['physics'], role) for role in work['roles'] or ('',)]
            work_at.setdefault(min(indices), []).append(work)
        # a study step has no box of its own (nothing is done or held there): it is a FlowStage naming the rows of
        # the boxes at work in it; a step without boxes only shows in the overview
        previous = self.build_tail
        for index, (title, subtitle, explanation, facts, _classes) in enumerate(steps):
            all_facts = list(facts) + ([('Study', label)] if index == 0 else [])
            if index == 0:
                all_facts += [(f'count: {name}', text) for name, text in count_facts]
            runs_in = title + (f' ({subtitle})' if subtitle else '')
            boxes = []
            work_here = {}   # physics -> its work box of this step
            if index in work_at:
                row = self._row('physics_work')
                for work in work_at[index]:   # the work box names the study step: its subtitle and description
                    name = work['physics'].name
                    work_here[name] = self.work_keys[name] = f'work:{name}'
                    self._add(work_here[name], 'physics_work', row, work['lanes'], name,
                              title + (f' · {subtitle}' if subtitle else ''),
                              [('Runs in', runs_in)] + work['facts'], after=previous,
                              explanation=_EXPLANATIONS['physics_work'].format(step=runs_in, what=explanation))
                    boxes.append(work_here[name])
            ends = dict.fromkeys(work_here.values())   # the last boxes of this step (a job replaces its physics' box)
            if index in jobs_at:
                row = self._row('solver')
                for job in jobs_at[index]:
                    above = work_here.get(job['physics'].name)   # None: its physics works in an earlier step
                    self._add(job['key'], 'solver', row, job['lanes'], job['title'], job['subtitle'],
                              [('Runs in', runs_in)] + job['facts'], after=(above,) if above else previous,
                              explanation=_EXPLANATIONS['solver'].format(step=title))
                    ends.pop(above, None)
                    ends[job['key']] = None
                    boxes.append(job['key'])
            at_work = tuple(dict.fromkeys(boxes + [key for key, job_classes in classes.items()
                                                   if job_classes & set(_classes)]))
            self.stages.append(FlowStage(title, subtitle, explanation, tuple(all_facts), tuple(boxes), at_work))
            previous = tuple(ends) or previous
        self.study_tail = previous

    def _job_class(self, physics_spec, role, study_type, background_step) -> str:
        """Class of a solver job (_ALL_JOBS): 'background' for a background physics' job when the study has a
        background stage, 'stepper' for a time stepper, else 'solve'."""
        physics_type = self._physics_type(physics_spec)
        if (background_step and study_type is not None and physics_type is not None
                and _is_background(self.spec, physics_spec, physics_type, study_type.name)):
            return 'background'
        return 'stepper' if role == 'stepper' else 'solve'

    def add_output_step(self, lanes):
        study = self.spec.study
        stored = ', '.join(str(name) for name in study.stored_fields) or 'every field (none chosen)'
        facts = [('Stored fields', stored), ('Derived values', str(len(self.spec.derived_values))),
                 ('Analytic curves', str(len(self.spec.analytic_curves))),
                 ('Derived curves', str(len(self.spec.derived_curves)))]
        self._add('output', 'output', self._row('output'), (0.0, lanes), 'Results', 'snapshots, derived values, files',
                  facts, after=self.study_tail)

    def add_unplaced_step(self, lanes):
        """The 'unplaced' step only when an entry landed there (filled by _target before)."""
        if 'unplaced' in self.steps:
            step = self.steps['unplaced']
            if step['row'] < 0:
                step['row'] = self._row('unplaced')
                step['lane_end'] = float(lanes)

    # estimate placement

    def place_memory(self, memory):
        """Book every memory item at its step. A physics' items: 'kept' and processor memory at its set-up box, the
        rest (study-long, run phases, factors) at its work box in the study. An item tagged as a solver job's
        (core.memory_estimate.solver_item): 'kept' at the physics' set-up box too (allocated in the build, where the
        ledger measures it with the physics; it keeps the tag in its label), the rest at the job's work box. A run
        phase is measured whole, so it is never split: a phase in which exactly one job has
        items goes whole to that job's work box (the physics' own items labelled with the physics), any other phase
        to the physics' work box (job items keep the tag in their label)."""
        groups = (('kept', ((label, size, '') for label, size in memory.items)),
                  ('run', ((label, size, '') for label, size in memory.run_items)),
                  ('transient', ((label, size, phase) for phase, label, size in memory.transient_items)),
                  ('external', ((label, size, '') for label, size in memory.external_items)),
                  ('external_transient', ((label, size, phase)
                                          for phase, label, size in memory.external_transient_items)),
                  ('host', ((label, size, '') for label, size in memory.host_items)))
        entries = []   # (step key, group, label, bytes, phase as labelled, solver (key, label) or None)
        for group, items in groups:
            for label, size, phase in items:
                key, short = self._memory_step(label)
                entries.append((key, group, short, int(size), phase, self._solver_entry(key, short)))
        phase_jobs = {}   # (physics step key, phase) -> work step keys of the jobs with items in the phase
        for key, group, _short, _size, phase, solver in entries:
            if group in _PHASE_GROUPS:
                phase_jobs.setdefault((key, phase), set()).update([solver[0]] if solver else [])
        for key, group, short, size, phase, solver in entries:
            source = short   # as the estimator booked it: the label a solve method's steps name
            physics = key.split(':', 1)[1] if key.startswith('physics:') else None
            if physics is not None and group in _PHASE_GROUPS:
                jobs = phase_jobs[(key, phase)]
                if len(jobs) == 1:   # one job at work in the phase: whole at that job
                    key = next(iter(jobs))
                    short = solver[1] if solver is not None else f"physics '{physics}': {short}"
                else:
                    key = self.work_keys[physics]
            elif solver is not None and group != 'kept':   # a job's 'kept' item: the physics' set-up box (the build)
                key, short = solver
            elif physics is not None and group not in ('kept', 'host'):
                key = self.work_keys[physics]
            elif key.startswith('materials:') and group not in ('kept', 'host'):
                # model-wide study memory ('model: ' run / phase items), never a build box's: the snapshot fetch
                # temporaries at the results step, the fixed-point / feedback copies of the run at what the study
                # follows (the couplings box, else the model step)
                key = ('output' if group in _PHASE_GROUPS and 'output' in self.steps
                       else 'couplings' if 'couplings' in self.steps else 'model')
            self._target(key)['memory'].append(MemoryEntry(group, short, size,
                                                           self._memory_step(phase)[1] if phase else '', source))

    def _solver_entry(self, key, label):
        """(solver step key, label without the tag) of a physics step's memory label carrying a solver job's tag, None
        when untagged or that job has no step (not resolved in this study)."""
        match = _SOLVER_TAG.match(label) if key.startswith('physics:') else None
        if match is None:
            return None
        solver_key = self.solver_keys.get((key.split(':', 1)[1], match.group(2)))
        return None if solver_key is None else (solver_key, match.group(1) + match.group(3))

    def place_methods(self, memory) -> tuple:
        """(FlowMethods, notes) of the estimate's solve methods (MemoryEstimate.methods), joined with the entries the
        other place_* booked (call it last): each step at the box of its solver job (else the physics' work box), the
        memory entries it creates by MemoryEntry.source, its run-time entries by their recipe label, every 'kept'
        entry of the physics as held from the build, and what the physics' study boxes book besides (unclaimed). A
        setting the method resolves (SolveMethod.resolved) is written beside its fact of the job's boxes. Notes: a
        step naming an entry the chart does not hold."""
        methods, notes = [], []
        for method in memory.methods:
            key, _ = self._memory_step(f'{method.owner}: ')
            if not key.startswith('physics:'):
                notes.append(f"A solve method of '{method.owner}' belongs to no physics of this chart.")
                continue
            physics = key.split(':', 1)[1]
            roles = [role for (owner, role) in self.solver_keys if owner == physics]
            self.method_set_up[physics] = method.set_up
            study_boxes = [self.work_keys[physics]] + [self.solver_keys[(physics, role)] for role in roles]
            booked = [(box, entry) for box in [key] + study_boxes for entry in self.steps[box]['memory']]
            timed = [(box, entry) for box in study_boxes for entry in self.steps[box]['time']]
            keys = [step.key for step in method.steps]
            objects, steps, claimed = [], [], set()   # claimed: id() of the entries a step names (entries hold dicts)
            again = {}   # memory item label -> the later steps that take its memory once more
            for index, step in enumerate(method.steps):
                for label in step.again:
                    again[label] = again.get(label, ()) + (index,)
            for index, step in enumerate(method.steps):
                created = []
                for held in step.creates:
                    found = [(box, entry) for box, entry in booked if entry.source == held.label]
                    if not found:
                        notes.append(f"Physics '{physics}', solve step '{step.title}': the chart holds no memory "
                                     f"item '{held.label}'.")
                    for box, entry in found:
                        claimed.add(id(entry))
                        created.append(MethodObject(box, entry, keys.index(held.since) if held.since else index,
                                                    keys.index(held.until) if held.until else len(keys) - 1,
                                                    again.get(held.label, ())))
                work = []
                for label in step.work + step.also_work:
                    found = [(box, entry) for box, entry in timed if _recipe_label(entry.item.label) == label]
                    if not found and self.has_run_time and label in step.work:
                        notes.append(f"Physics '{physics}', solve step '{step.title}': the run-time estimate has no "
                                     f"item '{label}'.")
                    claimed.update(id(entry) for _box, entry in found)
                    work += found
                box = self.solver_keys.get((physics, step.role), self.work_keys[physics])
                steps.append(FlowMethodStep(step, box, tuple(created), tuple(work)))
                objects += created
            objects += [MethodObject(box, entry, -1, len(keys) - 1) for box, entry in booked
                        if entry.group == 'kept' and id(entry) not in claimed]
            unclaimed = tuple((box, entry) for box, entry in booked
                              if entry.group != 'kept' and id(entry) not in claimed)
            unclaimed_time = tuple((box, entry) for box, entry in timed
                                   if entry.source == 'run' and id(entry) not in claimed)
            for role, name, text in method.resolved:
                notes += self._resolve_setting(physics, role, name, text)
            methods.append(FlowMethod(physics, tuple(study_boxes), tuple(steps), tuple(objects), unclaimed,
                                      unclaimed_time, method.equation, method.symbols, method.diagram, method.set_up))
        return tuple(methods), notes

    def place_set_up_actions(self):
        """Write what each physics' set-up box does, in build order (FlowStep.actions): its solvers chosen, the
        physics created on its mesh (the arrays kept from the build: call it after place_memory and place_methods),
        its subpixel / conformal arrays taken from the materials step, its features applied, then its finalize (after
        every physics and the first state-dependent material values: model.builder), told by the solve method's
        set_up text or, without one, what it may do."""
        from ..core.gpu_memory import format_bytes   # GUI-thread safe (the only gpu_memory function the GUI calls)
        for name, parts in self.set_ups.items():
            step = self.steps[f'physics:{name}']
            actions = []
            if parts['solvers']:
                several = len(parts['solvers']) > 1
                actions.append(('Choose the solvers' if several else 'Choose the solver',
                                '; '.join(parts['solvers']) + '. ' + ('They compute' if several else 'It computes')
                                + ' nothing yet: the work is in the solver boxes of the study.'))
            kept = sum(entry.bytes for entry in step['memory'] if entry.group == 'kept')
            actions.append((f"Place the physics on mesh '{parts['mesh']}'",
                            'The physics is created with its settings.'
                            + (f' The arrays kept for the whole run are allocated: {format_bytes(kept)} (the memory '
                               'items below).' if kept else '')))
            handed = [prefix.rstrip(': ') for prefix in _PER_PHYSICS_PREFIXES
                      if any(entry.label.startswith(prefix) for entry in step['memory'])]
            if handed:
                actions.append(('Take the model-wide geometry', f"Its {' and '.join(handed)} arrays are made from "
                                'the interface geometry of the materials step.'))
            if parts['features']:
                actions.append(('Apply the features', ', '.join(parts['features']) + '.'))
            # finalize: after every physics is created, its features applied and the state-dependent material values
            # first applied (model.builder), so the last action of the box
            if self.method_set_up.get(name):
                actions.append(('Prepare for the study', self.method_set_up[name]))
            else:   # no solve method says what the build already computes
                actions.append(('Prepare for the study',
                                'Some physics already assemble their equations or factorise a matrix here. The '
                                'estimate books that work in the boxes of the study; after a build, the finalize row '
                                'under Measured shows the time it took here.'))
            step['actions'] = tuple(actions)

    def _resolve_setting(self, physics, role, name, text) -> list:
        """Write what the automatic value of solver setting `name` becomes beside its fact in the box of the job
        (physics, role); a note when the job or the setting is not in the chart."""
        solver_type = self.solver_types.get((physics, role))
        param = next((param for param in getattr(solver_type, 'params', ()) if param.name == name), None)
        if param is None:
            return [f"Physics '{physics}': its solve method resolves the setting '{name}' of the {role} solver, which "
                    'this chart does not show.']
        fact_name = f'setting: {param.label or param.name}'
        box = self.steps[self.solver_keys[(physics, role)]]
        box['facts'] = tuple((fact, f'{value} (automatic: {text})' if fact == fact_name else value)
                             for fact, value in box['facts'])
        return []

    def place_time(self, items, source):
        self.has_run_time = self.has_run_time or source == 'run'
        for item in items:
            key, short = self._time_step(item, source)
            seconds = item.counts()[1] * (item.seconds_per_unit or 0.0)
            if not math.isfinite(seconds):   # listed in the notes; kept out of the step sums
                self.bad_times.append(f'{item.label}: {item.count!r} x {item.seconds_per_unit!r} s')
                seconds = 0.0
            self._target(key)['time'].append(TimeEntry(short, item, source, seconds))

    def place_not_estimated(self, labels):
        for label in labels:
            match = _PHYSICS_PREFIX.match(label)
            coupling = _COUPLING_PREFIX.match(label)
            if match and f'physics:{match.group(1)}' in self.steps:
                short = _physics_rest(match, label)
                # a job's work without a recipe (TimeContext.solver_work), else the physics' own study work
                job = self._solver_entry(f'physics:{match.group(1)}', short)
                key, short = job if job is not None else (self.work_keys[match.group(1)], short)
            elif coupling and 'couplings' in self.steps:
                key, short = 'couplings', label
            else:
                key, short = 'unplaced', label
            self._target(key)['not_estimated'].append(short)

    def place_repeats(self, study_time, study_overheads, noun) -> list:
        """A repeated study (noun: (one pass, passes), e.g. sweep values): the 'run' / 'build' / 'output' entries
        take their seconds over the whole run from the whole-study estimates (items '<pass label>: <item label>'; an
        output item written once has no prefix), each pass a repeat part; a pass item of no entry (work the one-pass
        estimate lacks: a kept mesh meshed by the first value) becomes an entry, an entry no pass has keeps 0 s.
        Returns notes."""
        notes = []
        overheads = study_overheads or {}
        for source, estimate in (('run', study_time), ('build', overheads.get('build')),
                                 ('output', overheads.get('output'))):
            if estimate is None:
                notes.append(f'No whole-run estimate of the {_SOURCE_NOUNS[source]} items: they show one {noun[0]} '
                             'only.')
                continue
            places = {entry.item.label: (key, index) for key, step in self.steps.items()
                      for index, entry in enumerate(step['time']) if entry.source == source}
            parts = {}
            for item in estimate.items:
                seconds = item.counts()[1] * (item.seconds_per_unit or 0.0)
                if not math.isfinite(seconds):   # listed in the notes; kept out of the step sums
                    self.bad_times.append(f'{item.label}: {item.count!r} x {item.seconds_per_unit!r} s')
                    seconds = 0.0
                label = _matched_label(item.label, places)
                if label is None:   # placed by its label without the pass prefix
                    pass_label, _, label = item.label.partition(': ')
                    if not label:
                        pass_label, label = '', item.label
                    if label not in places:
                        key, short = self._time_step(replace(item, label=label), source)
                        self._target(key)['time'].append(TimeEntry(short, replace(item, label=label), source, 0.0))
                        places[label] = (key, len(self.steps[key]['time']) - 1)
                else:
                    pass_label = _pass_label(item.label, label)
                parts.setdefault(places[label], []).append((pass_label, item.counts()[1], seconds))
            for key, index in places.values():
                found = parts.get((key, index), [])
                self.steps[key]['time'][index] = replace(
                    self.steps[key]['time'][index], seconds=sum(seconds for *_, seconds in found),
                    repeats=tuple(found) if any(pass_label for pass_label, *_ in found) else ())
            if source == 'run':
                self.repeat_labels = tuple(dict.fromkeys(pass_label for found in parts.values()
                                                         for pass_label, *_ in found if pass_label))
        return notes

    def place_measured(self, build_record, study_summary, used, noun=('', ''), timed=False) -> list:
        """Book the build ledger stages and the time_check of a run (a repeated study: every pass summed, its parts
        kept per entry and step); timed: the run has run times (place_run_times), so of the stages only the memory and
        of the time_check only the counts are booked. Returns notes on what could not be matched."""
        notes = []
        summary = study_summary if isinstance(study_summary, dict) else {}
        stages = {}
        for owner, size in _record_value(build_record, 'gpu_breakdown') or ():
            stages.setdefault(str(owner), [None, None])[0] = int(size)
        stage_seconds, note = ({}, '') if timed else _stage_seconds(build_record, study_summary, noun)
        notes += [note] if note else []
        for owner, seconds in stage_seconds.items():
            stages.setdefault(owner, [None, None])[1] = seconds
        for owner, (size, seconds) in stages.items():
            step = self._target(build_step(owner, self.steps, used))
            step['measured_stages'].append(MeasuredStage(owner, size, seconds))
        record = summary.get('time_check')
        if not record:
            if study_summary is not None and not timed:
                notes.append('The run recorded no time check (there was no machine speed profile when it ran): no '
                             'measured study times.')
            return notes
        places = {entry.item.label: (key, index) for key, step in self.steps.items()
                  for index, entry in enumerate(step['time']) if entry.source == 'run'}
        found = {}
        for item_record in record.get('items') or ():   # a repeated study lists each pass: '<pass>: <label>'
            label = _matched_label(item_record['label'], places)
            if label is not None:
                found.setdefault(label, []).append((_pass_label(item_record['label'], label), item_record))
        for label, records in found.items():
            key, index = places[label]
            single = len(records) == 1 and not records[0][0]
            self.steps[key]['time'][index] = replace(self.steps[key]['time'][index],
                                                     measured=counts_only(records) if timed else
                                                     records[0][1] if single else _summed_record(records))
        runs = record.get('runs') or ()
        if not timed:
            self._book_groups(record.get('groups'))
            for run in runs:
                self._book_groups(run['groups'], str(run['label']))
        if runs:
            labels = tuple(str(run['label']) for run in runs)
            # a parameter estimation or study is estimated as one upper bound over every run ('estimation (N runs)':
            # time_estimate._repeated), never pass by pass: nothing to compare its runs with
            if self.repeat_labels and labels != self.repeat_labels and self.spec.study.estimation is None \
                    and self.spec.study.parameter_study is None:
                notes.append(f"The run measured {len(labels)} {noun[1] or 'passes'} ({', '.join(labels)}), the "
                             f"estimate counts {len(self.repeat_labels)} ({', '.join(self.repeat_labels)}): a failed "
                             'or cancelled pass is missing from the measured times.')
            self.repeat_labels = labels
        elif noun[0] and found:
            notes.append(f'This run summary keeps no per-{noun[0]} records (written before they were kept): Compute '
                         'again for the measured times per pass.')
        if self.spec.study.adaptation is not None:
            notes.append('The estimate counts the first refinement level only; the measured times add up every level.')
        return notes

    def _book_groups(self, groups, repeat_label=None):
        """Add the measured seconds of time_check seconds groups to their steps (repeat_label None: the whole run's
        measured_study_seconds, else one pass part of measured_study_repeats)."""
        per_step = {}   # step key -> [measured seconds, their estimate at the measured counts]
        for group in groups or ():
            seconds = group.get('measured_seconds')
            if seconds is not None:
                sums = per_step.setdefault(self._group_step(group.get('group', 'study')), [0.0, 0.0])
                sums[0] += float(seconds)
                sums[1] += float(group.get('estimated_seconds') or 0.0)
        for key, (seconds, estimated) in per_step.items():
            target = self.study_rest if key == _STUDY_REST else self._target(key)
            if repeat_label is None:
                target['measured_study_seconds'] = (target['measured_study_seconds'] or 0.0) + seconds
                target['timed_estimate_seconds'] = (target['timed_estimate_seconds'] or 0.0) + estimated
            else:
                target['measured_study_repeats'].append((repeat_label, seconds))

    def place_study_rest(self):
        """The measured study seconds no solver timer covers, as (seconds, their estimate at the measured counts,
        ((pass label, seconds), ...)) or None when the run recorded none: what the run-time items without a timer
        of their own are measured against. A model with one physics shows it at that physics' work box (the work is
        that physics'), which then holds it as FlowStep.study_rest; several physics cannot share it, so it stays a
        whole-model figure (SolveFlow.study_rest)."""
        seconds = self.study_rest['measured_study_seconds']
        if seconds is None:
            return None
        rest = (seconds, self.study_rest['timed_estimate_seconds'] or 0.0,
                tuple(self.study_rest['measured_study_repeats']))
        if len(self.work_keys) == 1:
            self.steps[next(iter(self.work_keys.values()))]['study_rest'] = rest
        return rest

    def place_measured_overheads(self, study_summary, repeated) -> list:
        """Measure the 'build' and 'output' time entries as groups (each item gets its group's measured / estimated
        ratio, as time_check does for the run items): every step's build items by the ledger stage seconds booked at
        that step (place_measured: the step its owner's memory and 'build of <owner>' items go to), a physics' set-up
        box less the counter-timed solver work its finalize did at build (time_check group seconds_at_build, which
        the run items price); the output items by the run's wall time outside its builds and study. A repeated study:
        the stage seconds are every build's (place_measured), as the entries' seconds count every build. Run after
        place_measured. Returns notes."""
        notes = []
        summary = study_summary if isinstance(study_summary, dict) else {}
        at_build, total_at_build = _seconds_at_build_by_step(self.spec, summary.get('time_check') or {}, repeated,
                                                             self.steps)
        unassigned = total_at_build - sum(at_build.values()) if total_at_build is not None else None
        if total_at_build is None and any(entry.source == 'build' for step in self.steps.values()
                                          for entry in step['time']):
            notes.append("The set-up boxes' measured build items include the solver work done at build "
                         '(factorisations in finalize), which the solver steps also count: only the summary of a '
                         'Compute separates it.')
        elif unassigned is not None and unassigned > 0.0:   # a group of no physics' timer (an older summary)
            at_build['model'] = at_build.get('model', 0.0) + unassigned
        for key, step in self.steps.items():
            if key == 'unplaced' or not any(entry.source == 'build' for entry in step['time']):
                continue
            seconds = [stage.seconds for stage in step['measured_stages'] if stage.seconds is not None]
            if seconds:
                self._measure_group(key, 'build', max(sum(seconds) - at_build.get(key, 0.0), 0.0))
        output_seconds = _output_seconds(summary)
        if output_seconds is not None and 'output' in self.steps:
            self._measure_group('output', 'output', output_seconds)
            self.steps['output']['measured_stages'].append(
                MeasuredStage('run time outside the build and the study', None, output_seconds))
        return notes

    def place_measured_phases(self, study_summary) -> list:
        """Book the run's measured phases (summary phase_memory {physics: {phase: record}}, study.measured_phase) on
        the step booking that phase's entries: the physics' work box or, for a phase one solver job works in
        (place_memory), that job's; a phase no transient entry of those steps names is a note (the estimator and the
        study disagree on the phase name). Returns notes."""
        notes = []
        summary = study_summary if isinstance(study_summary, dict) else {}
        for physics, phases in (summary.get('phase_memory') or {}).items():
            if physics not in self.work_keys:
                notes.append(f"Measured run phases of physics '{physics}', which this chart does not show: "
                             + ', '.join(phases))
                continue
            keys = [self.work_keys[physics]] + [solver_key for (owner, _role), solver_key in self.solver_keys.items()
                                                if owner == physics]
            booked = {}   # phase -> step key (place_memory keeps a phase on one step)
            for step_key in keys:
                for entry in self.steps[step_key]['memory']:
                    if entry.group in _PHASE_GROUPS:
                        booked[entry.phase] = step_key
            unmatched = [phase for phase in phases if phase not in booked]
            unbooked = [phase for phase in unmatched if phase in _STUDY_PHASES]   # measured by every such study
            misnamed = [phase for phase in unmatched if phase not in _STUDY_PHASES]
            for phase in unbooked:   # shown at the physics' work box, against no estimate
                booked[phase] = self.work_keys[physics]
            if unbooked:
                notes.append(f"Physics '{physics}': the run measured phase(s) {', '.join(unbooked)}, for which its "
                             'memory estimate books no arrays (shown at its work box against no estimate).')
            if misnamed:
                notes.append(f"Physics '{physics}': the run measured phase(s) {', '.join(misnamed)}, which its memory "
                             'estimate books no item in (an estimator phase name to fix).')
            for step_key in keys:
                self.steps[step_key]['measured_phases'] = tuple(
                    (phase, record) for phase, record in phases.items() if booked.get(phase) == step_key)
        return notes

    def place_counters(self, study_summary):
        """What each solver kept of the run (summary 'solvers'), at its box; what the physics itself kept (its loops, a
        solver without a job of its own), at its work box."""
        for physics, key in self.work_keys.items():
            self.steps[key]['counters'] = tuple(solver_counters(study_summary, physics).items())
        for (physics, role), key in self.solver_keys.items():
            self.steps[key]['counters'] = tuple(solver_counters(study_summary, physics, role).items())

    def place_reported_factors(self, study_summary):
        """Book the cuDSS permanent device bytes (the factor cuDSS keeps, its plan figure: last plan) every solver of a
        physics reports in the run summary's 'solvers' counters (role runtimes and the physics' own:
        _CUDSS_PERMANENT_COUNTERS), one value per solver that planned a factor: a role's on its job's step when that
        step books the external factor items (place_memory), else on the physics' work step."""
        summary = study_summary if isinstance(study_summary, dict) else {}
        for physics, record in (summary.get('solvers') or {}).items():
            key = self.work_keys.get(physics)
            if key is None or not isinstance(record, dict):
                continue
            owners = [(key, record.get('counters') or {})]
            for role, role_record in (record.get('roles') or {}).items():
                solver_key = self.solver_keys.get((physics, role))
                factors_there = solver_key is not None and any(
                    entry.group == 'external' for entry in self.steps[solver_key]['memory'])
                owners.append((solver_key if factors_there else key, (role_record or {}).get('counters') or {}))
            reported = {}
            for step_key, counters in owners:
                reported.setdefault(step_key, []).extend(
                    int(counters[name]) for name in _CUDSS_PERMANENT_COUNTERS
                    if isinstance(counters.get(name), (int, float)) and counters[name] > 0)
            for step_key, values in reported.items():
                self.steps[step_key]['reported_factors'] = tuple(values)

    def _measure_group(self, key, source, seconds):
        """Book measured `seconds` on the `source` time entries of step `key` (a group: each entry is scaled by the
        group's measured / estimated ratio); nothing when the group has no estimated seconds."""
        entries = self.steps[key]['time']
        estimated = sum(entry.seconds for entry in entries if entry.source == source)
        if not estimated > 0.0:
            return
        ratio = float(seconds) / estimated
        for index, entry in enumerate(entries):
            if entry.source != source:
                continue
            item = entry.item
            entries[index] = replace(entry, measured={   # entry.seconds: the whole run (every pass of a repeated study)
                'label': item.label, 'unit': item.unit, 'count_kind': item.count_kind, 'predicted_count': entry.count,
                'measured_count': None, 'count_ratio': None, 'predicted_seconds_per_unit': item.seconds_per_unit,
                'unit_ratio': ratio, 'group': f'{source}: {key}',
                'measured_seconds_per_unit': (item.seconds_per_unit or 0.0) * ratio,
                'measured_seconds': entry.seconds * ratio})

    def _group_step(self, group):
        """Step key of a time_check seconds group ('a / b / c' counter path; 'study' = the untimed rest of the study,
        no step's: _STUDY_REST)."""
        if group == 'study':
            return _STUDY_REST
        path = group.split(' / ')
        if len(path) >= 2 and path[0] == 'solvers':
            if len(path) >= 4 and path[2] == 'roles' and (path[1], path[3]) in self.solver_keys:
                return self.solver_keys[(path[1], path[3])]
            if path[1] in self.work_keys:   # the physics' own timer: its work in the study
                return self.work_keys[path[1]]
        return 'unplaced'

    def _target(self, key):
        """The step dict of key; the 'unplaced' step is created on first use (row set by add_unplaced_step)."""
        if key not in self.steps:
            if key != 'unplaced':
                raise KeyError(f"solve flow: no step '{key}'")
            self._add('unplaced', 'unplaced', -1, (0.0, 1.0), 'Unplaced estimate items',
                      'items no step of this chart matches')
        return self.steps[key]

    def _memory_step(self, label):
        """(step key, label without its prefix) of a memory item label."""
        mesh = None
        match = _MESH_PREFIX.match(label)
        if match and f'mesh:{match.group(1)}' in self.steps:
            mesh, label = match.group(1), match.group(2)
        match = _PHYSICS_PREFIX.match(label)
        if match and f'physics:{match.group(1)}' in self.steps:
            return f'physics:{match.group(1)}', _physics_rest(match, label)
        match = _FEATURE_PREFIX.match(label)
        if match and f'physics:{match.group(1)}' in self.steps:
            return f'physics:{match.group(1)}', f'feature {match.group(2)}: {match.group(3)}'
        if label.startswith(_PER_PHYSICS_PREFIXES):   # a physics' own smoothing / conformal arrays: its set-up
            named = _NAMED_PHYSICS.search(label)          # box, where its stages allocate them
            if named and f'physics:{named.group(1)}' in self.steps:
                return f'physics:{named.group(1)}', label
        if label.startswith(_MODEL_PREFIXES):
            mesh = mesh if mesh is not None else self._default_mesh()
            if mesh is not None and f'materials:{mesh}' in self.steps:
                return f'materials:{mesh}', label
        if label.startswith('grid transfer ') and 'couplings' in self.steps:
            return 'couplings', label
        return 'unplaced', label if mesh is None else f"mesh '{mesh}': {label}"

    def _time_step(self, item, source):
        """(step key, label without its prefix) of a TimeItem."""
        label = item.label
        if source == 'output':
            return 'output', label
        if source == 'build' and label.startswith(BUILD_OWNER_PREFIX):   # where that owner's memory items are booked
            key = self._memory_step(f'{label[len(BUILD_OWNER_PREFIX):]}: ')[0]
            return ('model' if key == 'unplaced' else key), label
        match = _MESH_PREFIX.match(label)
        if match and f'mesh:{match.group(1)}' in self.steps:
            return f'mesh:{match.group(1)}', match.group(2)
        if source == 'build':
            return 'model', label
        match = _SNAPSHOT_PREFIX.match(label)
        if match:
            return 'output', label
        match = _PHYSICS_PREFIX.match(label)
        if match and f'physics:{match.group(1)}' in self.steps:
            physics, short = match.group(1), _physics_rest(match, label)
            role = item.role   # priced by the job's recipe, else timed by the job's timer (its seconds counter)
            path = tuple(item.seconds_counter or ())
            if not role and len(path) >= 4 and path[0] == 'solvers' and path[2] == 'roles' and path[1] == physics:
                role = path[3]
            key = self.solver_keys.get((physics, role)) if role else None
            if key is not None:
                return key, short
            # the physics' own study work; a job without a box: there too, labelled with the job as its memory items
            # are (SOLVER_ITEM_PREFIX)
            return self.work_keys[physics], solver_item(role, short) if item.role else short
        return 'unplaced', label

    def _default_mesh(self):
        used = self.spec.used_meshes()   # the first mesh may carry no physics (then it is not in the chart)
        return used[0].name if used else None

    def _physics_type(self, physics_spec):
        try:
            return self.registry.physics_type(physics_spec.type)
        except KeyError:
            return None

    def _physics_label(self, physics_spec):
        physics_type = self._physics_type(physics_spec)
        return physics_type.label if physics_type is not None else str(physics_spec.type)


def _repeat_noun(spec) -> tuple:
    """(one pass, passes) of a study the run repeats (sweep values, symmetry sectors, evaluations, refinement levels),
    ('', '') when it runs once."""
    study = spec.study
    settings = study.settings if isinstance(study.settings, dict) else {}
    sectors = bool(settings.get('parity_sectors'))
    if study.sweep is not None and study.parameter_study is None:
        return ('sweep value / sector', 'sweep values / sectors') if sectors else ('sweep value', 'sweep values')
    if study.estimation is not None:   # the outer loop: sectors run inside each evaluation (study_estimation)
        return 'evaluation', 'evaluations'
    if study.parameter_study is not None:   # likewise (study_sampling)
        return 'parameter set', 'parameter sets'
    if sectors:
        return 'symmetry sector', 'symmetry sectors'
    if study.adaptation is not None:
        return 'refinement level', 'refinement levels'
    return '', ''


def _matched_label(label, known):
    """The longest known item label that `label` is ('<label>') or ends with ('<pass>: <label>'), None when none."""
    best = None
    for candidate in ([label] if label in known else []) + [label[index + 2:] for index in range(len(label))
                                                             if label.startswith(': ', index)]:
        if candidate in known and (best is None or len(candidate) > len(best)):
            best = candidate
    return best


def _pass_label(label, item_label):
    """The pass prefix of '<pass>: <item label>' ('' for the item label itself)."""
    return '' if label == item_label else label[:-len(item_label) - 2]


def _summed_record(records):
    """One measured record of a repeated study's pass records [(pass label, time_check item record)]: counts and
    seconds summed (None when a pass lacks one), the count ratio against the passes' predictions and the time per unit
    ratio against their pricing at the measured counts; 'repeats' (pass label, measured count, seconds)."""
    counts, seconds, predicted, priced, repeats = [], [], 0.0, 0.0, []
    for pass_label, record in records:
        measured = record.get('measured_count')
        used = float(record.get('predicted_count') or 0.0) if measured is None else float(measured)
        per_unit = record.get('measured_seconds_per_unit')
        counts.append(measured)
        seconds.append(None if per_unit is None else used * float(per_unit))
        predicted += float(record.get('predicted_count') or 0.0)
        priced += used * float(record.get('predicted_seconds_per_unit') or 0.0)
        repeats.append((pass_label, measured, seconds[-1]))
    count = None if any(value is None for value in counts) else float(sum(counts))
    total = None if any(value is None for value in seconds) else float(sum(seconds))
    first = records[0][1]
    return {'label': first.get('label'), 'unit': first.get('unit'), 'count_kind': first.get('count_kind'),
            'predicted_count': predicted, 'measured_count': count,
            'count_ratio': count / predicted if count is not None and predicted > 0 else None,
            'unit_ratio': total / priced if total is not None and priced > 0 else None,
            'measured_seconds': total, 'repeats': tuple(repeats)}


def _stage_seconds(build_record, study_summary, noun) -> tuple:
    """({build ledger stage: wall seconds}, note): one build's (the build record) when the study runs once, every
    build's summed (summary build_stage_seconds_total) when it repeats; {} and why when a repeated study has no sum
    (a Build only, or a summary from before the sum was kept)."""
    if not noun[0]:
        pairs = _record_value(build_record, 'stage_seconds') or ()
    else:
        pairs = (study_summary or {}).get('build_stage_seconds_total') if isinstance(study_summary, dict) else None
        if pairs is None:
            return {}, (f'Build times are not shown: the estimate counts the builds of every {noun[0]}, and '
                        + ('a Build makes one (Compute to measure them all).' if study_summary is None else
                           'this run summary keeps the last build only (Compute again).'))
    seconds = {}
    for owner, value in pairs:
        seconds[str(owner)] = seconds.get(str(owner), 0.0) + float(value)
    return seconds, ''


def _reuses_build(spec) -> bool:
    """Whether one build takes every value of the study's sweep or parameter study (reuse_build)."""
    return any(getattr(varied, 'reuse_build', False) is True
               for varied in (spec.study.sweep, spec.study.parameter_study) if varied is not None)


def _seconds_at_build(spec, check, repeated):
    """time_check seconds_at_build (counter-timed study work done at build) of the builds the measured build seconds
    count: the check's own (a repeated study: every pass summed; one reused sweep build: its first pass), None when a
    repeated check keeps no per-pass records."""
    runs = check.get('runs') or ()
    if not repeated:
        seconds = check.get('seconds_at_build')
    elif not runs:
        seconds = None
    elif _reuses_build(spec):
        seconds = runs[0].get('seconds_at_build')
    else:
        seconds = check.get('seconds_at_build')
    return float(seconds) if isinstance(seconds, (int, float)) else None


def _seconds_at_build_by_step(spec, check, repeated, steps) -> tuple:
    """({set-up step key: seconds}, total or None) of the counter-timed study work done at build (time_check
    seconds_at_build; the builds the measured build seconds count, as _seconds_at_build): per seconds group
    'solvers / <physics> / ...' at that physics' set-up box; total None when the check keeps no such record."""
    total = _seconds_at_build(spec, check, repeated)
    if total is None:
        return {}, None
    runs = check.get('runs') or ()
    reused = repeated and runs and _reuses_build(spec)
    groups = (runs[0].get('groups') if reused else check.get('groups')) or ()
    per_step = {}
    for group in groups:
        seconds = group.get('seconds_at_build')
        path = str(group.get('group', '')).split(' / ')
        if isinstance(seconds, (int, float)) and seconds > 0.0 and len(path) >= 2 and path[0] == 'solvers' \
                and f'physics:{path[1]}' in steps:
            per_step[f'physics:{path[1]}'] = per_step.get(f'physics:{path[1]}', 0.0) + float(seconds)
    return per_step, total


def _output_seconds(summary):
    """Wall seconds of a run summary outside its builds and its study (set-up, events, summary, output), None when
    the summary lacks one of wall_time / build_seconds_total / study_seconds."""
    values = [summary.get(name) for name in ('wall_time', 'build_seconds_total', 'study_seconds')]
    if not all(isinstance(value, (int, float)) for value in values):
        return None
    wall, build, study = (float(value) for value in values)
    return max(wall - build - study, 0.0)


def _build_stage_seconds(build_record):
    """Sum of a build record's ledger stage seconds (validation and estimates included), else its build_seconds,
    None without either."""
    stages = _record_value(build_record, 'stage_seconds')
    if stages:
        return sum(float(seconds) for _owner, seconds in stages)
    seconds = _record_value(build_record, 'build_seconds')
    return float(seconds) if isinstance(seconds, (int, float)) else None


def _model_memory(backend, memory, study_summary) -> tuple:
    """ModelMemory figures of a gpu run (none on the cpu backend or without an estimate): the pool at the study's peak
    against the summary run_memory (the pool's reserved high-water mark of the study above the baseline: measured), the
    factors outside the pool against the summary external_memory (cuDSS's own plan memory estimates: reported)."""
    if memory is None or backend == 'cpu':
        return ()
    summary = study_summary if isinstance(study_summary, dict) else {}
    run_bytes = (summary.get('run_memory') or {}).get('measured_bytes')
    external_bytes = (summary.get('external_memory') or {}).get('measured_bytes')
    figures = [ModelMemory(('run', 'transient'), 'Graphics card arrays at their peak during the study',
                           "every step's arrays, the largest phase counted, the direct-solver factors not included",
                           memory.gpu_steady + memory.gpu_run,
                           measured=int(run_bytes) if isinstance(run_bytes, (int, float)) else None)]
    if memory.external_peak or isinstance(external_bytes, (int, float)):
        figures.append(ModelMemory(('external', 'external_transient'),
                                   'Direct-solver factors at their peak',
                                   "every step's factors, the largest phase counted; reported by cuDSS (its "
                                   'factorisation plans), which allocates them itself',
                                   memory.external_peak,
                                   reported=int(external_bytes) if isinstance(external_bytes, (int, float)) else None))
    return tuple(figures)


def _record_value(record, name):
    """Attribute or dict entry `name` of a build record (BuildSummary or its dict), None when absent."""
    if record is None:
        return None
    if isinstance(record, dict):
        return record.get(name)
    return getattr(record, name, None)


def _recipe_label(label):
    """A run-time item's label as its recipe named it: without the "mesh '<m>': " and "physics '<p>': " prefixes."""
    match = _MESH_PREFIX.match(label)
    if match:
        label = match.group(2)
    match = _PHYSICS_PREFIX.match(label)
    return _physics_rest(match, label) if match else label


def _physics_rest(match, label):
    """The item part of a matched "physics '<p>'..." label: after ': ', else the whole label (' (<reason>)')."""
    rest = match.group(2)
    return rest[2:] if rest.startswith(': ') and len(rest) > 2 else label


def _resolved_roles(spec, registry, physics_spec, parameters, plain_roles):
    """({role: ResolvedSolver}, problem text) of a physics in the spec's study ({} and the reason on failure)."""
    try:
        return resolved_solvers(spec, registry, physics_spec, spec.study.type, parameters, plain_roles), ''
    except KeyError as exc:   # unknown physics type: validation reports it
        return {}, f"physics '{physics_spec.name}': unknown type {exc}"
    except ValueError as exc:
        return {}, f'Solvers of {exc}'


def _feature_label(physics_type, feature):
    if physics_type is None:
        return str(feature.type)
    try:
        return physics_type.feature_type(feature.type).label
    except KeyError:
        return str(feature.type)


def _settings_facts(solver_type, values):
    """('setting: <label>', value) of every resolved solver value, in the type's Param order; a choice by its
    drop-down text."""
    facts, seen = [], set()
    for param in solver_type.params:
        if param.name in values:
            seen.add(param.name)
            value = values[param.name]
            choice = dict(getattr(param, 'choice_labels', None) or ()).get(value) if isinstance(value, str) else None
            facts.append((f'setting: {param.label or param.name}', choice or _value_text(value, param.unit)))
    for name in sorted(set(values) - seen):   # resolved extras (an auto back end's choice)
        facts.append((f'resolved: {name}', _value_text(values[name], '')))
    return facts


def _counted(count, noun) -> str:
    """'1 feature', '2 features'."""
    return f'{count} {noun}' + ('' if count == 1 else 's')


def _value_text(value, unit):
    if isinstance(value, float):
        text = f'{value:.6g}'
    else:
        text = str(value)
    return f'{text} {unit}' if unit and unit != '1' else text


def _mesh_subtitle(kind, estimate):
    if estimate is None:
        return f'{kind}, no estimate'
    if estimate.kind == TENSOR_MESH:
        axes = [estimate.nx, estimate.ny] + ([estimate.nz] if getattr(estimate, 'z_edges', None) is not None else [])
        return f"{' x '.join(str(int(count)) for count in axes)} cells"
    elements = getattr(estimate, 'n_elements', getattr(estimate, 'n_cells', 0))
    built = '' if getattr(estimate, 'counts_built', False) else ' (estimated)'
    return f'{int(elements):,} elements{built}'


def _mesh_facts(estimate):
    if estimate is None:
        return [('Estimate', 'not available (see the Validation tab)')]
    facts = []
    if estimate.kind == TENSOR_MESH:
        facts.append(('Cells (with padding)', f'{int(estimate.n_cells):,}'))
        facts.append(('Cells without padding', ' x '.join(str(int(count)) for count in estimate.window_axis_cells)))
        facts.append(('Cell size', f'{estimate.dx_min:.4g} - {estimate.dx_max:.4g} m'))
        if estimate.dt is not None:
            facts.append(('Largest stable time step', f'{estimate.dt:.4g} s'))
        if estimate.npml_sides:
            facts.append(('Padding cells', ', '.join(f'{face} {count}' for face, count in estimate.npml_sides.items()
                                                     if count)))
        if estimate.note:
            facts.append(('Note', estimate.note))
    else:
        for name in ('n_elements', 'n_nodes', 'n_cells'):
            value = getattr(estimate, name, None)
            if isinstance(value, (int, float)):
                facts.append((name.replace('n_', '').capitalize(), f'{int(value):,}'))
        facts.append(('Counts', 'from the built mesh' if getattr(estimate, 'counts_built', False)
                      else 'estimated from the element sizes (build the mesh for exact counts)'))
    return facts


# --- teaching fields and diagram contexts ---------------------------------------------------------------------------

_NO_TEACHING = {'equation': '', 'symbols': (), 'diagram': ''}
# box kind -> its teaching fields (FlowStep.equation / symbols / diagram); a mesh's depend on its kind (_mesh_teaching)
_MODEL_TEACHING = {
    'model': {'equation': r'\text{memory the run needs} \le \text{memory free on the graphics card}',
              'symbols': (), 'diagram': ''},
    'materials': {'equation': r'p_{c} = p(\text{material painted on cell } c)',
                  'symbols': (('p_{c}', 'a material property stored for cell c: thermal conductivity, permittivity, '
                                        'density, ... (one array per property and field)'),),
                  'diagram': ''},
}
_ELEMENT_MATERIALS_TEACHING = {
    'equation': r'p_{e} = p(\text{material painted on element } e)',
    'symbols': (('p_{e}', 'a material property stored for element e: thermal conductivity, permittivity, density, '
                          '... (one value per element)'),)}


def _mesh_teaching(kind, dimensions) -> dict:
    """Teaching fields of a mesh box: how a field becomes numbers on this kind of mesh."""
    if kind == TENSOR_MESH:
        axes = ('x', 'y', 'z')[:max(int(dimensions), 1)]
        index = ','.join('ijk'[:len(axes)])
        count = r'\,'.join(f'n_{axis}' for axis in axes)
        return {'equation': rf'u(\mathbf{{x}}) &\approx u_{{{index}}} \quad \text{{inside cell }} ({index}) \\ '
                            rf'N &= {count} \quad \text{{numbers per field}}',
                'symbols': ((rf'u_{{{index}}}', 'the value of a field (temperature, potential, ...) in that cell'),
                            (', '.join(f'n_{axis}' for axis in axes), 'the number of cells along '
                             + ', '.join(axes)),
                            ('N', 'the unknowns of one field: one per cell')),
                'diagram': 'mesh_patch',
                'explanation': 'The region is cut into a grid of rectangular cells; each field becomes one number '
                               'per cell. Where the physics needs them, absorbing layers and padding cells are '
                               'added around the edges.'}
    tetrahedra = kind == 'tetrahedra'
    return {'equation': r'u(\mathbf{x}) \approx \sum_{i} u_i\, \varphi_i(\mathbf{x})',
            'symbols': (('u_i', 'the value of the field at node i: these are the unknowns'),
                        (r'\varphi_i', 'the basis function of node i: 1 at node i, 0 at every other node, a simple '
                                       'polynomial inside each ' + ('tetrahedron' if tetrahedra else 'triangle'))),
            'diagram': 'fem_tet' if tetrahedra else 'fem_p1',
            'explanation': 'The mesher fills the region with ' + ('tetrahedra' if tetrahedra else 'triangles')
                           + ' (skipped when an identical mesh is still kept from an earlier build); each field '
                           'becomes numbers at the corners of the elements (for some physics also along their '
                           'edges or on their faces).'}


def mesh_context(estimate, dimensions) -> dict:
    """The diagram context of a mesh (app_state.flow_diagrams docstring lists the keys) from its estimate (None: the
    dimension only)."""
    context = {'dimension': int(dimensions)}
    if estimate is None:
        return context
    context['mesh_kind'] = estimate.kind
    if estimate.kind == TENSOR_MESH:
        sides = estimate.npml_sides
        widths = {'x': estimate.dx_cells, 'y': estimate.dy_cells, 'z': estimate.dz_cells}
        for axis, count in zip('xyz', estimate.window_axis_cells):
            context[f'n{axis}'] = int(count)
            cells, low = widths[axis], int(sides.get(f'{axis}_lo', 0))
            window = cells[low:len(cells) - int(sides.get(f'{axis}_hi', 0))]
            if len(window):
                context[f'd{axis}'] = float(min(window))
            context[f'{axis}_widths'] = tuple(float(width) for width in cells[:low + 16])
            context[f'padding_{axis}'] = low
        context['cells'] = int(estimate.n_cells)
        if estimate.dt is not None:
            context['dt'] = float(estimate.dt)
    else:
        for key, name in (('elements', 'n_elements'), ('nodes', 'n_nodes'), ('edges', 'n_edges'),
                          ('faces', 'n_faces')):
            value = getattr(estimate, name, None)
            if isinstance(value, (int, float)) and value > 0:
                context[key] = int(value)
        context['h_min'], context['h_max'] = float(estimate.dx_min), float(estimate.dx_max)
        context['cells'] = int(estimate.n_elements)
    return context


def physics_context(mesh, counts, backend, tolerance, study_summary, physics) -> dict:
    """The diagram context of a physics: its mesh's (mesh_context) and the study's numbers (counts: a
    time_estimate.StudyCounts or None), the run backend, its first solver tolerance and, after a run, the residual
    history its summary records (nonlinear_solve)."""
    context = dict(mesh)
    context['backend'] = backend
    if counts is not None:
        context['study'] = counts.type
        values = counts.counts
        for key, name in (('duration', 'duration'), ('frequencies', 'harmonic_points'), ('wanted', 'eigenpairs'),
                          ('iterations', 'iterations')):
            if isinstance(values.get(name), (int, float)) and values[name] > 0:
                context[key] = values[name]
        if 'dt' in context and 'duration' in context:
            context['steps'] = int(math.ceil(values.get('step_duration', context['duration']) / context['dt']))
    if tolerance is not None:
        context['tolerance'] = tolerance
    record = ((study_summary or {}).get('nonlinear_solve') or {}).get(physics) if isinstance(study_summary,
                                                                                             dict) else None
    if isinstance(record, dict) and record.get('residual_history'):
        context['residuals'] = tuple(float(value) for value in record['residual_history'])
        if isinstance(record.get('tolerance'), (int, float)):
            context['tolerance'] = float(record['tolerance'])
    return context


# iteration counters of the solver runtimes (summary solvers.<physics>.roles.<role>.counters; core.time_estimate
# SolverWork.counter paths), any of them the job's rounds
_ITERATION_COUNTERS = ('cg_iterations', 'gmres_iterations', 'iterations')


def solver_counts_context(study_summary, physics, role) -> dict:
    """measured_iterations / measured_solves of a solver job from the run summary's role counters ({} without a
    run or counters)."""
    if not isinstance(study_summary, dict):
        return {}
    counters = (((study_summary.get('solvers') or {}).get(physics) or {}).get('roles') or {}).get(role, {})
    counters = counters.get('counters') if isinstance(counters, dict) else None
    if not isinstance(counters, dict):
        return {}
    context = {}
    iterations = next((counters[name] for name in _ITERATION_COUNTERS
                       if isinstance(counters.get(name), (int, float)) and counters[name] > 0), None)
    if iterations is not None:
        context['measured_iterations'] = float(iterations)
        if isinstance(counters.get('solves'), (int, float)) and counters['solves'] > 0:
            context['measured_solves'] = float(counters['solves'])
    return context


# --- study steps ----------------------------------------------------------------------------------------------------

# solver job classes (_Builder._job_class) a study step runs: the jobs of background physics, time steppers, the
# other jobs of the solved physics; the jobs of a step are drawn in a row right below it
_ALL_JOBS = ('background', 'stepper', 'solve')
_SOLVED_JOBS = ('stepper', 'solve')
_BACKGROUND = ('Background stage', 'stationary solve of the physics the study does not solve itself',
               'Physics the study does not solve itself are solved first as steady-state (stationary) problems, then '
               'every coupling from them applies once.', [], ('background',))
_PHYSICS_DRIVES = ('Optical drives', 'drives built from the solved optics, one per scan position',
                   'After the background stage and the static states, the drives of every solved physics are built '
                   'from the solved optics (Brillouin scattering: one more optical solve per scan position, reusing '
                   'the prepared solver, and the optical forces on the solid from it). The run-time and memory items '
                   'of the drives are listed at the solid physics, the scan solves at the optics.', [], ())


_MODAL_NONLINEARITY = ('Nonlinear mode coefficients', 'static solves along each listed mode',
                       'After the resonance snapshots, each listed mode of a solid with Duffing coefficients is pushed '
                       'by static forces of its own shape (about 10 to 20 nonlinear static solves per mode, each a few '
                       'Newton iterations) and a Duffing model is fitted to the force against the amplitude; the shown '
                       'resonance and the snapshots stay as they are.', [], ())


_DISPERSION_SWEEP = ('Band diagram', 'bands along a path of wave vectors',
                     'After the resonance snapshots, a periodic cell with a band diagram feature is solved along its '
                     'path of wave vectors: full eigen solves at a few of them, and at all the others a small problem '
                     'built from the modes of those, with a check of every band; where the check fails, one more full '
                     'solve follows. The shown resonance and the snapshots stay as they are. The memory and run-time '
                     'items named after the band sweep are listed at the physics and its eigen solver.', [],
                     _SOLVED_JOBS)


def _study_steps(spec, study_type, counts, run_time, registry):
    """[(title, subtitle, explanation, facts, job classes run there)] of the study run (the study module's own
    order)."""
    if study_type is None:
        return [(str(spec.study.type), '', 'Unknown study type.', [], _ALL_JOBS)]
    name = study_type.name
    values = counts.counts if counts is not None else {}
    background = [_BACKGROUND] if study_type.background_study and _has_background(spec, registry, name) else []
    if name == TIME_DEPENDENT_STUDY:
        duration = values.get('duration')
        dt = run_time.dt_limit if run_time is not None else math.inf
        ticks = f'{duration:.4g} s' if duration else ''
        stages = stage_rows(counts.values) if counts is not None else ()
        if duration and math.isfinite(dt) and dt > 0:
            steps = planned_steps(counts.values, dt, common_ticks(spec))
            ticks = (f'{steps:,} time steps in {len(stages)} stages' if stages
                     else f'{steps:,} time steps of {dt:.4g} s')
        return [('Time loop', ticks,
                 'Runs in chunks of about 0.1 s of real time. In each time step the couplings apply, every physics '
                 'advances (a physics with "every n" on every n-th step; steady-state physics re-solve when their '
                 'inputs change), probes record, and snapshots are taken at the output times.',
                 [('Duration', f'{duration:.6g} s')] if duration else [], _ALL_JOBS),
                ('Flush', 'the last partial steps and steady-state solves',
                 'At the end (also after a cancel) the couplings apply once more, a physics with "every n" steps over '
                 'its unfinished window and every steady-state physics solves once more.', [], _SOLVED_JOBS)]
    if name == STATIONARY_STUDY:
        return [('Stationary solve', 'every physics, repeated until consistent',
                 'Every physics solves in order and the couplings apply; when the couplings form a loop, the solves '
                 'repeat until the relative change falls below the tolerance.', [], _ALL_JOBS)]
    if name == FREQUENCY_DOMAIN_STUDY:
        points = values.get('harmonic_points')
        if _harmonic_readers(spec, registry, name):   # study._run_coupled_wavelengths: no background stage
            return [
                ('Pulsed harmonic physics', 'time-stepped physics only, if any',
                 'Time-harmonic physics solved by time stepping run one short broadband pulse until the energy in '
                 'the domain has decayed; no coupling applies during the pulse.', [], ('stepper',)),
                ('Wavelength loop', (f'{points} wavelengths, ' if points else '') + 'every physics per wavelength',
                 'A coupling reads a time-harmonic physics, so there is no background stage: for each wavelength '
                 'every physics, the steady-state ones included, solves in a stationary fixed point with the '
                 "couplings, and one snapshot 'lambda = <nm> nm' is kept; the last wavelength stays loaded.", [],
                 _ALL_JOBS)]
        return background + [
            ('Pulsed harmonic physics', 'time-stepped physics only, if any',
             'Time-harmonic physics solved by time stepping run one short broadband pulse until the energy in the '
             'domain has decayed; no coupling applies during the pulse.', [], ('stepper',)),
            ('Wavelength loop', f'{points} wavelengths' if points else '',
             'For each wavelength every time-harmonic physics solves in order and one snapshot '
             "'lambda = <nm> nm' is kept; the last wavelength stays loaded.", [], ('solve',))]
    if name == PORT_SWEEP_STUDY:
        return background + [
            ('Port excitations', 'one pulse per port and mode',
             'The modes of every port are found once. Then each port mode in turn sends one short light pulse into the '
             'device, from zero fields, and time steps follow it until the energy left in the model has decayed or the '
             'longest pulse time is reached. The waves that arrive at all ports during one pulse give one column of '
             'the S matrix. One snapshot is kept, after the last pulse.', [], _SOLVED_JOBS)]
    if name == MODE_ANALYSIS_STUDY:
        return background + [('Mode solve', '', 'Every mode physics finds its modes, then one snapshot per mode '
                                                "('mode k: n_eff = ...').", [], _SOLVED_JOBS)]
    if name == EIGENFREQUENCY_STUDY:
        pairs = values.get('resonances') or values.get('eigenpairs')
        settings = spec.study.settings if isinstance(spec.study.settings, dict) else {}
        search = settings.get('search', 'nearest')
        later = ([_MODAL_NONLINEARITY] if _has_modal_nonlinearity(spec) else []) + (
            [_DISPERSION_SWEEP] if _has_dispersion_sweeps(spec) else [])
        how = ('the eigenvalue solver prepares the system once around the target frequency, then iterates until the '
               'resonances converge' if search == 'nearest' else
               'the eigenvalue solver prepares the system once per shift (each target, or shifts spread over the '
               'band; solids and membranes without loss also count the resonances below a frequency by extra '
               'factorisations), then iterates at each until its resonances converge')
        return background + [
            ('Eigen solve', f'{pairs:g} resonances' if isinstance(pairs, (int, float)) and pairs else '',
             'An optional prestress solve, then the search for the requested resonances (a number of them, near a '
             f'target or in a band): {how}.', [], _SOLVED_JOBS),
            ('Resonance snapshots', '', "One snapshot per resonance ('resonance k: lambda = ..., Q = ...'); "
                                        'resonance 1 stays loaded.', [], ())] + later
    if name == LINEAR_BUCKLING_STUDY:
        modes = values.get('buckling_modes')
        return background + [
            ('Buckling solve', f'{modes} buckling modes' if modes else '',
             'The static state of every load, then the stress stiffness of that state and the search for the '
             'smallest positive load factors at which the loaded structure buckles: the eigenvalue solver prepares '
             'the system once, then iterates until the load factors converge. Loads marked constant are solved once '
             'more alone; the factors then multiply the other loads only. One snapshot per buckling mode '
             "('buckling mode k: ...'), mode 1 stays loaded.", [], _SOLVED_JOBS)]
    if name == ELECTROSTATIC_PULL_IN_STUDY:
        points = values.get('equilibria')
        return background + [
            ('Pull-in curve', f'{points} deflections' if points else '',
             'For each deflection the field, the force on the solid and the solid itself are solved in turn until '
             'voltage and shape repeat; the largest voltage is then refined (pull-in), and with a stop the closed '
             "state is followed back to the release voltage. One snapshot per equilibrium ('bias point k: V = "
             "...'); the pull-in point stays loaded.", [], _SOLVED_JOBS)]
    if name == LOAD_PATH_STUDY:
        points = values.get('path_points')
        return background + [
            ('Load path', f'at most {points} equilibria' if points else '',
             'The constant loads are solved first. Then all other loads grow together with one load factor, step by '
             'step along the curve of load over displacement: each step solves displacement and load factor together, '
             'so the curve is followed over its peaks, where the structure snaps through. One snapshot per '
             "equilibrium ('path point k: load factor = ..., stable'); the last one stays loaded.", [], _SOLVED_JOBS)]
    if name == NONLINEAR_VIBRATION_STUDY:
        settings = spec.study.settings if isinstance(spec.study.settings, dict) else {}
        search = ([('Resonance for the drive frequency', f"{settings.get('window_modes', 4)} resonances",
                    'One search finds the resonances of the film, with its ports, by the shift-invert eigenvalue solver; '
                    'the drive frequency is laid a number of linewidths from the chosen one.', [], ())]
                  if around_resonance(settings) else [])
        return background + search + [
            ('Steady states', '',
             'The linear response and the resonances near the drive give a small set of shapes; on them the curve of all '
             'steady states is followed through its folds. The states are then put into the full equations on the mesh, '
             'and what is missing joins the shapes, until every reported state fulfils them. One snapshot per chosen '
             "state ('steady state k: ...'); the last one stays loaded.", [], _SOLVED_JOBS)]
    if name == PERIODIC_STEADY_STATE_STUDY:
        return background + [
            ('Periodic steady-state solve', 'all harmonics of one period at once',
             'The repeating state under periodic drives is found directly, without stepping through the start-up: the '
             'unknowns are the harmonics of the field (harmonic balance), the material laws are evaluated at time '
             'samples of one period, and Newton iterations repeat until the harmonic equations balance. One snapshot '
             "per stored sample of the period ('sample k: t = ...'); the end of the period stays loaded.", [],
             _SOLVED_JOBS)]
    if name == FREQUENCY_RESPONSE_STUDY:
        points = values.get('harmonic_points')
        drives = [_PHYSICS_DRIVES] if _has_physics_drives(spec) else []
        settings = spec.study.settings if isinstance(spec.study.settings, dict) else {}
        kept = {'all': 'one snapshot per frequency', 'last': 'a snapshot of the last frequency only',
                'none': 'no snapshot'}.get(settings.get('snapshots', 'all'), 'snapshots as the study setting chooses')
        search = ([('Resonance for the window', f"{settings.get('window_modes', 6)} resonances",
                    'One search finds the resonances of the physics the frequency window follows, by the shift-invert '
                    'eigenvalue solver; the range of the frequency loop is laid around the chosen one.', [], ())]
                  if around_resonance(settings) else [])
        return background + search + drives + [('Frequency loop', f'{points} frequencies' if points else '',
                              'One driven solve per frequency (or a faster reduced or modal sweep where chosen); '
                              f'{kept}.', [], _SOLVED_JOBS)]
    if name == OPTIMIZATION_STUDY:
        iterations, starts = values.get('iterations'), int(values.get('starts') or 1)
        return [('Optimization loop', (f'up to {iterations} iterations' if iterations else '')
                 + (f' from each of {starts} starts' if iterations and starts > 1 else ''),
                 'A gradient-based optimiser (L-BFGS-B, or MMA under a volume limit, restarted per continuation stage) '
                 'changes the material densities of the design region: each evaluation writes them into the '
                 'material values, solves every physics the objective reads (each robust scenario when chosen) and '
                 'gets the gradient from one extra (adjoint) solve per solve (in the 3D time domain: one forward pulse '
                 'and one adjoint pulse per objective port); one snapshot per accepted iteration.', [], _ALL_JOBS)]
    if name == OPTOMECHANICS_STUDY:
        return background + [('Optical and mechanical solves', '',
                              'The static state of the solids and superfluid films, the optical modes or resonances '
                              'of the physics the coupling features name, then the mechanical resonances with the '
                              'optomechanical coupling strength g0 of each pair (one snapshot per mechanical mode).', [],
                              _SOLVED_JOBS)]
    if name == QUANTUM_NOISE_STUDY:
        points = values.get('analysis_frequencies')
        return background + [
            ('Optical and mechanical modes', '',
             'The optical resonances or modes of the physics the coupling and quantum features name, the mechanical '
             'resonances and the optomechanical coupling strength g0 of each pair (as in an optomechanics study).', [],
             _SOLVED_JOBS),
            ('Quantum noise', f'{points} analysis frequencies' if points else '',
             'Quantum noise of the linearised optical and mechanical modes from the quantum features present, in '
             'this order: the heat bath of each vibration mode, the laser drive (photons, cooling and occupation for '
             'each detuning), the measured light (noise spectra and the motion it resolves) and the feedback cooling '
             '(occupation for each feedback strength), then squeezing. Small linear algebra per detuning and per '
             'analysis frequency, no further field solve and no time-estimate item.', [], ())]
    if name == THERMAL_NOISE_STUDY:
        points = values.get('harmonic_points') or values.get('frequencies')
        return background + [
            ('Mode solve', 'the optical physics, if any',
             "The optical modes, one snapshot per mode ('mode k: n_eff = ...'): the field that weighs the thermal "
             'fluctuations.', [], _SOLVED_JOBS),
            ('Thermal noise', f'{points} frequencies' if isinstance(points, (int, float)) and points else '',
             'Per frequency the heat response to the fluctuating sources, weighted by the mode, gives the noise '
             'spectra.', [], _SOLVED_JOBS)]
    if name == NONLINEAR_STUDY:
        feedback = ([('Feedback rounds', 'background and channel solves, repeated until consistent',
                      'A coupling feeds a nonlinear physics back into a background physics: rounds of background '
                      'solve, background couplings and channel solves until the fields change by less than the '
                      'tolerance (one more background solve when nothing feeds back into the study physics).', [],
                      _ALL_JOBS)] if _feedback_couplings(spec, registry, name) else [])
        return background + [('Channel solves', 'one frequency channel after the other',
                              'The frequency channels solve in cascade, each driven by the channels before it '
                              '(undepleted: one linear solve per channel; pump-depleted: sweeps over the channels '
                              'until they agree, by fixed-point sweeps or Newton as chosen).', [], _SOLVED_JOBS)
                             ] + feedback + [
            ('Channel snapshots', '', 'One snapshot per channel.', [], ())]
    return background + [(study_type.label, '', (study_type.summary or study_type.description)
                          + ' (The solve flow has no detailed step list for this study type.)', [], _SOLVED_JOBS)]


def _has_physics_drives(spec):
    """True when a solved physics (StudySpec.solved_physics) has an enabled feature whose drive the frequency_response
    study binds after its background stage (solver_hooks.PhysicsDriveSolver: definition_helpers.
    PHYSICS_DRIVE_FEATURES)."""
    return any(feature.enabled and feature.type in PHYSICS_DRIVE_FEATURES
               for physics_spec in spec.physics if spec.study.solves(physics_spec.name)
               for feature in physics_spec.features)


def _has_modal_nonlinearity(spec):
    """True when a physics the study solves (StudySpec.solved_physics) has an enabled feature the eigenfrequency study
    solves after its resonance snapshots (solver_hooks.ModalNonlinearitySolver:
    definition_helpers.MODAL_NONLINEARITY_FEATURES; a background solid's features are not run)."""
    return any(feature.enabled and feature.type in MODAL_NONLINEARITY_FEATURES
               for physics_spec in spec.physics if spec.study.solves(physics_spec.name)
               for feature in physics_spec.features)


def _has_dispersion_sweeps(spec):
    """True when a physics the study solves has an enabled feature that the eigenfrequency study solves along a path of
    wave vectors after its resonance snapshots (solver_hooks.DispersionSweepSolver:
    definition_helpers.DISPERSION_SWEEP_FEATURES)."""
    return any(feature.enabled and feature.type in DISPERSION_SWEEP_FEATURES
               for physics_spec in spec.physics if spec.study.solves(physics_spec.name)
               for feature in physics_spec.features)


def _harmonic_readers(spec, registry, study_name) -> list:
    """Enabled couplings reading a physics the frequency-domain study solves (study._run_frequency_domain: they make
    it the coupled wavelength scan)."""
    solved = {physics_spec.name for physics_spec, physics_type in known_physics(spec, registry)
              if not _is_background(spec, physics_spec, physics_type, study_name)}
    return [coupling for coupling in spec.couplings if coupling.enabled and coupling.source in solved]


def _feedback_couplings(spec, registry, study_name) -> list:
    """Enabled couplings from a solved physics into a background one (study._feedback_couplings: the solution
    feedback rounds)."""
    roles = {physics_spec.name: _is_background(spec, physics_spec, physics_type, study_name)
             for physics_spec, physics_type in known_physics(spec, registry)}
    return [coupling for coupling in spec.couplings if coupling.enabled and roles.get(coupling.source) is False
            and roles.get(coupling.target) is True]


def _optomechanical_solved(spec) -> set:
    """Physics an optomechanics / quantum_noise study solves (spec-side twin of study_optomechanics.
    optomechanical_roles): solids and films with an enabled optomechanical_coupling (listed as solved), the optical
    physics those name, and the optical physics of the quantum features (definition_quantum.quantum_optical_physics)."""
    from .definition_quantum import quantum_optical_physics
    solved = set(quantum_optical_physics(spec))
    for physics_spec in spec.physics:
        couplings = [feature for feature in physics_spec.features if feature.enabled
                     and feature.type == _OPTOMECHANICAL_FEATURE and isinstance(feature.params, dict)]
        if couplings and spec.study.solves(physics_spec.name):
            solved.add(physics_spec.name)
            solved.update(coupled_optical_name(feature) for feature in couplings)
    solved.discard('')
    return solved


def _has_background(spec, registry, study_name):
    """True when a physics runs as background in the study (not listed as solved, or its type does not list it)."""
    return any(_is_background(spec, physics_spec, physics_type, study_name)
               for physics_spec, physics_type in known_physics(spec, registry))


def _is_background(spec, physics_spec, physics_type, study_name) -> bool:
    """True when the physics runs as background in the study (not listed as solved, or its type does not list it;
    optomechanics / quantum_noise: not solved by its role, _optomechanical_solved)."""
    if study_name in OPTOMECHANICAL_STUDIES:
        return physics_spec.name not in _optomechanical_solved(spec)
    return not spec.study.solves(physics_spec.name) or study_name not in physics_type.supported_studies


# --- loops and totals -----------------------------------------------------------------------------------------------

def _loops(spec, builder):
    """FlowLoops of the repetitions around the build / study rows."""
    study = spec.study
    study_rows = [step['row'] for step in builder.steps.values() if step['kind'] in _STUDY_ROW_KINDS]
    first_study = min(study_rows, default=builder.row_of_kind['output'])   # no physics: around the results
    last_study = max(study_rows, default=first_study)
    first_build = builder.row_of_kind.get('mesh', builder.row_of_kind.get('couplings', first_study))
    loops = []
    settings = study.settings if isinstance(study.settings, dict) else {}
    if settings.get('parity_sectors'):
        loops.append(FlowLoop('Parity sectors', 'one build and run per symmetric / antisymmetric combination of the '
                                                'mirror faces, merged into one summary', first_build, last_study))
    if study.adaptation is not None:
        loops.append(FlowLoop('Mesh refinement', f'the first mesh and up to {study.adaptation.max_levels} refined '
                                                 'ones: the model is rebuilt on each', first_build, last_study))
    if study.sweep is not None:
        try:
            count = len(study.sweep.point_values())
        except (TypeError, ValueError):
            count = None
        reuse = getattr(study.sweep, 'reuse_build', False) is True
        what = f'{count} values of {study.sweep.parameter}' if count is not None else f'values of {study.sweep.parameter}'
        if study.sweep.peak_value:
            what += f' and up to {study.sweep.peak_runs} more around the peak of {study.sweep.peak_value}'
        goes_on = ', each from the state of the previous value' if study.sweep.continue_previous is True else ''
        loops.append(FlowLoop('Parameter sweep', f'{what}: ' + ('one build, the study reruns per value' if reuse
                                                                else f'a build and a run per value{goes_on}'),
                              first_study if reuse else first_build, last_study))
    if study.parameter_study is not None:
        reuse = _reuses_build(spec) and study.sweep is None
        loops.append(FlowLoop('Parameter study', f'{parameter_study_runs(spec):,} parameter sets: '
                                                 + ('the whole sweep for each' if study.sweep is not None
                                                    else 'one build, the study reruns per set' if reuse
                                                    else 'a build and a run per set'),
                              first_study if reuse else first_build, last_study))
    if study.estimation is not None:
        loops.append(FlowLoop('Parameter estimation', f'up to {estimation_runs(spec)} study runs of the search',
                              first_build, last_study))
    return tuple(loops)


def _totals(spec, backend, memory, run_time, overheads, study_time, build_record=None, study_summary=None,
            study_overheads=None, noun=('', ''), run=None):
    """(name, estimate text, measured text or None, reported text or None) rows of the totals (leading spaces of a
    name: its indent under the row it is a part of); measured from the build record (BuildSummary or dict) and the run
    summary (run_memory, external_memory, time_check, study_seconds, build stage sums, wall_time). Times are the whole
    run's (noun: _repeat_noun), plus one pass of a repeated study; run (flow_times.RunView): the parts of its clock."""
    from ..core.gpu_memory import format_bytes   # GUI-thread safe (the only gpu_memory function the GUI calls)
    from ..core.time_estimate import format_seconds
    summary = study_summary if isinstance(study_summary, dict) else {}

    def measured_bytes(value):
        return format_bytes(int(value)) if isinstance(value, (int, float)) else None

    def measured_seconds(value):
        return format_seconds(float(value)) if isinstance(value, (int, float)) else None
    run_memory = (summary.get('run_memory') or {}).get('measured_bytes')
    external = (summary.get('external_memory') or {}).get('measured_bytes')
    totals = []
    if memory is not None:
        if backend == 'cpu':
            totals.append(('Processor memory at the peak', format_bytes(memory.gpu_peak + memory.host)
                           + ' (device arrays live in processor memory on the cpu backend)', None))
        else:
            # the peak = the arrays (the pool: measured, build or study, whichever is larger) + the direct-solver
            # factors outside the pool (cuDSS's own figures: reported), each column the sum of the rows below it
            build_peak = _record_value(build_record, 'gpu_peak_bytes')
            pool_peak = (None if not isinstance(run_memory, (int, float))
                         else max(int(run_memory), int(build_peak or 0)))
            factors = bool(memory.external_peak or external)
            reported = int(external) if isinstance(external, (int, float)) else None
            peak_name = 'Graphics card memory at the peak' + (' (arrays + direct-solver factors)' if factors else '')
            if memory.device_peak != memory.gpu_peak + memory.external_peak:
                peak_name += '; the arrays and the factors peak at different times, so less than their sum'
            if pool_peak is None or not factors:
                peak_measured = measured_bytes(pool_peak)
            elif reported is None:
                peak_measured = f'{format_bytes(pool_peak)} (arrays only: no factor reported)'
            else:
                peak_measured = f'{format_bytes(pool_peak + reported)} (measured arrays + reported factors)'
            totals.append((peak_name, format_bytes(memory.device_peak), peak_measured,
                           measured_bytes(reported) if pool_peak is not None else None))
            totals.append(('  arrays at their peak (the build or the study, whichever is larger)',
                           format_bytes(memory.gpu_peak), measured_bytes(pool_peak)))
            totals.append(('    kept from the build', format_bytes(memory.gpu_steady),
                           measured_bytes(_record_value(build_record, 'session_gpu_bytes'))))
            totals.append(('    build high-water mark', format_bytes(memory.gpu_build_peak),
                           measured_bytes(build_peak)))
            totals.append(('    kept + added by the study', format_bytes(memory.gpu_steady + memory.gpu_run),
                           measured_bytes(run_memory)))
            if factors:
                totals.append(('  direct-solver factors at their peak', format_bytes(memory.external_peak),
                               None, measured_bytes(reported)))   # cuDSS's plan figures: reported, not measured
            if memory.host:
                totals.append(('Processor memory', format_bytes(memory.host), None))
    host = run.host_memory if run is not None else None
    if host is not None:
        totals.append(('Main memory of the whole program at its peak', '—',
                       f"{format_bytes(host['peak_bytes'])} ({format_bytes(host['peak_bytes'] - host['baseline_bytes'])} "
                       'more than before the run)'))

    def span(estimate):
        return (f'{format_seconds(estimate.seconds_guess)} ({rough_seconds(estimate.seconds_low)} - '
                f'{rough_seconds(estimate.seconds_high)}){estimate.outdated_text()}')
    if run is not None:
        whole = {'study': study_time if study_time is not None else None if noun[0] else run_time,
                 **{name: ((study_overheads if noun[0] else overheads) or {}).get(name) for name in ('build', 'output')}}
        totals = _run_totals(run, whole, run_time, noun, summary.get('builds'), span) + totals
        return tuple(row if len(row) == 4 else row + (None,) for row in totals)
    check = summary.get('time_check') or {}
    repeated = bool(noun[0])
    # the whole run first (what the steps show: every pass of a repeated study), then one pass of it
    study_measured = check.get('study_seconds', summary.get('study_seconds'))   # with the solver work done at build
    whole_study = study_time if study_time is not None else (None if repeated else run_time)
    if whole_study is not None:
        totals.append(('Study time of the whole run' + (f' (every {noun[0]})' if repeated else ''), span(whole_study),
                       measured_seconds(study_measured)))
    if repeated and run_time is not None:
        pass_seconds = [float(run['study_seconds']) for run in check.get('runs') or ()]
        if len(pass_seconds) > 8:   # a long sweep: the range (the boxes list each value)
            pass_text = (f'{format_seconds(min(pass_seconds))} - {format_seconds(max(pass_seconds))} over '
                         f'{len(pass_seconds)} {noun[1]}')
        else:
            pass_text = ' / '.join(format_seconds(seconds) for seconds in pass_seconds) or None
        totals.append((f'Study time of one {noun[0]} (estimate: the base parameter values; measured: each {noun[0]})',
                       span(run_time), pass_text))
    stage_seconds, _note = _stage_seconds(build_record, study_summary, noun)
    build_measured = (sum(stage_seconds.values()) if stage_seconds
                      else None if repeated else _build_stage_seconds(build_record))
    at_build = _seconds_at_build(spec, check, repeated)
    if build_measured is not None and at_build is not None:   # the Study row counts it (check study_seconds)
        build_measured = max(build_measured - at_build, 0.0)
    builds = summary.get('builds')
    build_estimate = ((study_overheads if repeated else overheads) or {}).get('build')
    output_estimate = ((study_overheads if repeated else None) or overheads or {}).get('output')
    for label, estimate, measured in (
            ('Build time (generic guesses' + ('; measured: less the solver work done at build, which the study '
                                              'time counts)' if at_build else ')')
             + (f', every build ({builds})' if repeated and builds else ', every build' if repeated else ''),
             build_estimate, build_measured),
            ('Output overhead (outside the builds and the study)', output_estimate, _output_seconds(summary))):
        if estimate is not None or measured is not None:
            totals.append((label, span(estimate) if estimate is not None else '—', measured_seconds(measured)))
    if isinstance(summary.get('wall_time'), (int, float)):
        totals.append(('Wall time of the whole run (builds, study, output)', '—', measured_seconds(summary['wall_time'])))
    return tuple(row if len(row) == 4 else row + (None,) for row in totals)   # (name, estimate, measured, reported)


def _run_totals(run, estimates, one_pass, noun, builds, span) -> list:
    """Time rows of _totals for a run with run times: the wall time and its parts, which add up to it; the solver work
    done at build is moved to the study, as the estimate (estimates {'build' | 'study' | 'output': TimeEstimate or
    None}) counts it there."""
    from ..core.time_estimate import combine, format_seconds
    record = run.record
    seconds = {name: record['parts'].get(name, {}).get('seconds', 0.0)
               - record['parts'].get(name, {}).get('not_covered_seconds', 0.0) for name in ('build', 'study', 'output')}
    at_build = run.build_solver_seconds
    seconds['build'], seconds['study'] = seconds['build'] - at_build, seconds['study'] + at_build
    known = [estimate for estimate in estimates.values() if estimate is not None]
    rows = [('Time of the whole run' + (f' (every {noun[0]})' if noun[0] else ''),
             span(combine(known)) if len(known) == len(estimates) else '—', format_seconds(run.wall_seconds))]
    several = f' ({builds} builds)' if isinstance(builds, int) and builds > 1 else ''
    moved = f', with {format_seconds(at_build)} of solver work done during the build' if at_build > 0.0 else ''
    for name, label in (('build', f'  build{several}'), ('study', f'  study{moved}'), ('output', '  results')):
        if name in record['parts'] or estimates[name] is not None:
            estimate = estimates[name]
            rows.append((label, '—' if estimate is None else span(estimate),
                         f'{format_seconds(seconds[name])} ({percent(run.share(seconds[name]))})'))
    rows.append((NOT_COVERED_ROW, '—', f"{format_seconds(record['not_covered_seconds'])} ({percent(run.not_covered_share)})"))
    passes = [entry[2] / entry[1] for entry in run.pass_seconds()]
    if noun[0] and (passes or one_pass is not None):
        measured = None
        if passes:
            measured = (format_seconds(passes[0]) if len(passes) == 1 else
                        f'{format_seconds(min(passes))} - {format_seconds(max(passes))}')
        rows.append((f'Time of one {noun[0]} (estimate: the study at the base parameter values; measured: the fastest '
                     'and the slowest, builds included)', '—' if one_pass is None else span(one_pass), measured))
    return rows
