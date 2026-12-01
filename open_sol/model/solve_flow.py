"""Solve flow of a model (GUI Solvers > Show solve flow): its build and study steps in run order, the solver every
physics role resolves to and the memory / run-time estimate items each step books. CPU only, GUI-thread safe.

Steps sit on rows (ROW_KINDS order; study steps take one row each) and over lanes: one lane slot per resolved solver
role of a physics (at least one), physics grouped by mesh, so a mesh / materials step spans its physics' lanes and the
model / couplings / study / output steps span every lane. Estimate items are matched to steps by their labels
(meshing.estimate_memory / model.time_estimate prefixes: "[mesh '<m>': ]physics '<p>': ", "feature '<p>.<f>': ",
"model: ", "subpixel smoothing: ", "conformal boundaries: ", "grid transfer ", "snapshots on mesh '<m>': ") and solver
time items to their role by the summary.json counter path ('solvers', physics, 'roles', role, ...). An item no rule
places goes to the 'unplaced' step, never dropped: a new label prefix needs a rule in _memory_step / _time_step.

Measured values (after a run of the same model): the build's memory ledger stages (BuildSummary gpu_breakdown /
stage_seconds, owners as model.builder tracks them) go to their step by owner (_ledger_step); the run summary's
time_check items to the time entry of the same label (a multi-run check: the last run's '<run>: <label>' record) and
its seconds groups to the step of their counter path ('study' = the rest of the study: the first study step). The
build and output overhead items are measured as groups the same way (place_measured_overheads: ledger stage seconds
per mesh step and for the rest of the build; the run's wall time outside its builds and study). Memory items are only
measured per step (the ledger's pool change), not one by one."""
import math
import re
from dataclasses import dataclass, fields, replace

from ..core.constants import TENSOR_MESH
from ..solvers.roles import BACKENDS, PRECISIONS, SOLVER_ROLES, resolved_precision
from .builder import CHECK_MESHING_STAGE
from .definition_helpers import PHYSICS_DRIVE_FEATURES
from .schema import (EIGENFREQUENCY_STUDY, FREQUENCY_DOMAIN_STUDY, FREQUENCY_RESPONSE_STUDY, MESH_PARAMS,
                     MODE_ANALYSIS_STUDY, NONLINEAR_STUDY, OPTIMIZATION_STUDY, OPTOMECHANICS_STUDY, STATIONARY_STUDY,
                     THERMAL_NOISE_STUDY, TIME_DEPENDENT_STUDY, known_physics, resolved_solvers, solver_backend,
                     solver_grid)
from .time_estimate import estimation_runs, study_counts

# mesh kind -> its drop-down text ('Rectangular cells', ...)
_MESH_KIND_LABELS = dict(next(param.choice_labels for param in MESH_PARAMS if param.name == 'kind'))

# row kind -> row label (left margin of the chart); study rows are 'study' too, one per study step
ROW_KINDS = {'model': 'Model', 'mesh': 'Meshes', 'materials': 'Materials', 'solver': 'Solver jobs',
             'physics': 'Physics', 'couplings': 'Couplings', 'study': 'Study', 'output': 'Results',
             'unplaced': 'Unplaced'}
# MemoryEntry.group -> what the bytes are (details panel)
MEMORY_GROUPS = {
    'kept': 'device, kept from the build on',
    'run': 'device, allocated by the study and kept',
    'transient': 'device, freed when its phase ends (phases never overlap: the largest counts)',
    'external': 'device outside the memory pool (factors kept by a direct solver), whole run',
    'external_transient': 'device outside the memory pool (factors kept by a direct solver), one phase',
    'host': 'processor memory',
}
# TimeEntry.source -> where the item comes from
TIME_SOURCES = {'run': 'one study run', 'build': 'build overhead (generic guess)', 'output': 'output overhead'}

# node names are identifiers (no quotes, no dots); the rest of a physics label: ': <item>' or ' (<reason>)'
_MESH_PREFIX = re.compile(r"^mesh '([^']+)': (.*)$", re.S)
_PHYSICS_PREFIX = re.compile(r"^physics '([^']+)'(.*)$", re.S)
_FEATURE_PREFIX = re.compile(r"^feature '([^'.]+)\.([^']+)': (.*)$", re.S)
_SNAPSHOT_PREFIX = re.compile(r"^snapshots on mesh '([^']+)': (.*)$", re.S)
_COUPLING_PREFIX = re.compile(r"^coupling '([^']+)'", re.S)
_MODEL_PREFIXES = ('model: ', 'subpixel smoothing: ', 'conformal boundaries: ')

_EXPLANATIONS = {
    'model': 'The model is checked, the parameters are evaluated, the geometry is resolved and the memory estimate '
             'is compared with the memory limits; then the build starts in the background.',
    'mesh': 'This mesh is built: the grid of rectangular cells with its absorbing layers and boundary padding, or '
            'the element mesh (the mesher runs unless an identical mesh is still kept from an earlier build).',
    'materials': 'The material values are written into the arrays of the physics on this mesh; arrays for materials '
                 'that change during the run, for data passed between coupled physics and for the treatment of '
                 'curved interfaces are allocated here.',
    'solver': 'The solver for this job is set up before its physics and handed to it. Its run-time items are '
              'counted here, but the work runs in the study steps below.',
    'physics': 'The physics is created on its mesh with the solvers above, its features (sources, boundaries, '
               'monitors) are applied, materials that follow other fields are updated once, and its equations are '
               'assembled into matrices (some solvers do their expensive preparation here).',
    'couplings': 'The couplings are added, the run is prepared and temporary build data is released; the model is '
                 'then ready for the study.',
    'output': 'Snapshots of the stored fields, derived values and feature results are collected; a saved run writes '
              'summary.json and results.npz.',
    'unplaced': 'Estimate items this chart cannot assign to any step. They still count in the totals.',
}


@dataclass(frozen=True)
class MemoryEntry:
    """One memory estimate item of a step: group (MEMORY_GROUPS key), label without the step's prefix, bytes, run
    phase (transient groups)."""
    group: str
    label: str
    bytes: int
    phase: str = ''


@dataclass(frozen=True)
class TimeEntry:
    """One priced run-time item of a step (core.time_estimate.TimeItem), its label without the step's prefix, its
    source (TIME_SOURCES key), its guess seconds and, after a run, its time_check item record (measured)."""
    label: str
    item: object
    source: str
    seconds: float
    measured: dict | None = None

    @property
    def measured_count(self):
        return None if self.measured is None else self.measured.get('measured_count')

    @property
    def measured_seconds(self):
        """Measured count (else the predicted one) x the measured seconds per unit of its timer group (the group's
        measured / estimated ratio applied to the item: items are not timed one by one); None without a measurement."""
        if self.measured is None or self.measured.get('measured_seconds_per_unit') is None:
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
    subtitle / facts ((name, text)) / explanation and the estimate entries booked at it."""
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
    measured_study_seconds: float | None = None   # time_check seconds groups booked here (None: none)

    @property
    def kept_bytes(self) -> int:
        """Bytes of its 'kept' entries: what the build ledger's pool change of the step measures."""
        return sum(entry.bytes for entry in self.memory if entry.group == 'kept')

    @property
    def measured_bytes(self):
        """Pool used-bytes change of its build stages, None when no stage recorded one."""
        sizes = [stage.bytes for stage in self.measured_stages if stage.bytes is not None]
        return sum(sizes) if sizes else None

    @property
    def measured_seconds(self):
        """Wall seconds of its build stages plus the study seconds booked here, None when nothing was measured."""
        seconds = [stage.seconds for stage in self.measured_stages if stage.seconds is not None]
        if self.measured_study_seconds is not None:
            seconds.append(self.measured_study_seconds)
        return sum(seconds) if seconds else None

    @property
    def memory_bytes(self) -> int:
        """Bytes of its entries (every group summed: a size indicator, not a peak)."""
        return sum(entry.bytes for entry in self.memory)

    @property
    def time_seconds(self) -> float:
        return sum(entry.seconds for entry in self.time)


@dataclass(frozen=True)
class FlowLoop:
    """A repetition around rows first_row..last_row (a sweep, refinement levels, parity sectors, an estimation)."""
    title: str
    text: str
    first_row: int
    last_row: int


@dataclass(frozen=True)
class FlowLink:
    """An enabled coupling between two physics steps (keys)."""
    source: str
    target: str
    label: str


@dataclass(frozen=True)
class SolveFlow:
    """The chart: steps, row labels (index = FlowStep.row), lane count, loops, coupling links, totals ((name,
    estimate text, measured text or None)), notes (missing estimates, resolution failures) and whether measured values
    of a run were given."""
    steps: tuple
    rows: tuple
    lanes: float
    loops: tuple = ()
    links: tuple = ()
    totals: tuple = ()
    notes: tuple = ()
    backend: str = 'gpu'
    measured: bool = False

    def step(self, key):
        """The step `key`; KeyError when the chart has none."""
        for step in self.steps:
            if step.key == key:
                return step
        raise KeyError(f"solve flow has no step '{key}'")


def solve_flow(spec, registry, parameters, meshes, memory=None, plain_roles=frozenset(), run_time=None,
               overheads=None, study_time=None, time_message='', build_record=None, study_summary=None) -> SolveFlow:
    """SolveFlow of the spec: meshes {used mesh name: estimate or None}; memory the (fitted) MemoryEstimate or None;
    plain_roles of meshing.fitted_memory_estimate; run_time the priced per_run TimeEstimate (counters kept: solver items
    go to their role) or None; overheads estimate_overheads(per_run=True) ({} / None without a profile); study_time the
    whole-study TimeEstimate (totals only); time_message why run_time is None. build_record (a BuildSummary or its
    dict) and study_summary (the run summary dict): measured values of a run of this same model (the caller checks
    that), None before a run."""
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
    builder.add_study_steps(parameters, lanes, run_time)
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
    measured = build_record is not None or study_summary is not None
    if measured:
        notes += builder.place_measured(build_record, study_summary, used)
        notes += builder.place_measured_overheads(build_record, study_summary, used, _several_runs(spec))
    builder.add_unplaced_step(lanes)
    if builder.bad_times:
        notes.append('Time items with a non-finite estimate (an estimate bug; counted as 0 s here): '
                     + '; '.join(builder.bad_times))
    links = tuple(FlowLink(f'physics:{coupling.source}', f'physics:{coupling.target}', coupling.name)
                  for coupling in spec.couplings if coupling.enabled
                  and coupling.source in physics_lanes and coupling.target in physics_lanes)
    loops = _loops(spec, builder)
    totals = _totals(spec, backend, memory, run_time, overheads, study_time, build_record, study_summary)
    return SolveFlow(builder.finished_steps(), tuple(builder.rows), lanes, loops, links, totals, tuple(notes), backend,
                     measured)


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
        self.solver_keys = {}   # (physics, role) -> step key
        self.bad_times = []     # labels of time items whose seconds are not finite (an estimate bug)

    def _row(self, kind, label=None):
        if kind not in self.row_of_kind or kind == 'study':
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
                           'measured_stages': [], 'measured_study_seconds': None}
        self.order.append(key)

    def finished_steps(self):
        return tuple(FlowStep(**{**self.steps[key], 'memory': tuple(self.steps[key]['memory']),
                                 'time': tuple(self.steps[key]['time']),
                                 'not_estimated': tuple(self.steps[key]['not_estimated']),
                                 'measured_stages': tuple(self.steps[key]['measured_stages'])})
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

    def add_mesh_steps(self, mesh_name, estimate, start, end):
        mesh_spec = next((mesh for mesh in self.spec.meshes if mesh.name == mesh_name), None)
        kind = getattr(mesh_spec, 'kind', TENSOR_MESH)
        facts = [('Kind', _MESH_KIND_LABELS.get(kind, str(kind)))] + _mesh_facts(estimate)
        users = [physics.name for physics in self.spec.physics_on(mesh_name)]
        facts.append(('Used by', ', '.join(users) or 'nothing'))
        self._add(f'mesh:{mesh_name}', 'mesh', self._row('mesh'), (start, end), f"Mesh '{mesh_name}'",
                  _mesh_subtitle(kind, estimate), facts, after=('model',))
        self._add(f'materials:{mesh_name}', 'materials', self._row('materials'), (start, end),
                  f"Materials on '{mesh_name}'", f'{len(self.spec.materials)} materials', after=(f'mesh:{mesh_name}',))

    def add_physics_steps(self, physics_spec, mesh_name, start, end, roles, plain_roles):
        name = physics_spec.name
        self.mesh_of_physics[name] = mesh_name
        solver_row = self._row('solver')
        physics_row = self._row('physics')
        solver_keys = []
        for index, (role, resolved) in enumerate(roles.items()):
            key = f'solver:{name}:{role}'
            self.solver_keys[(name, role)] = key
            solver_keys.append(key)
            solver_type = resolved.solver_type
            precision = resolved_precision(solver_type, resolved.values)
            facts = [('Physics', name), ('Job', SOLVER_ROLES.get(role, role)),
                     ('Chosen by', f"solver node '{resolved.node}'" if resolved.node else 'Automatic'),
                     ('Solver type', f'{solver_type.label} ({solver_type.name})'),
                     ('Precision', PRECISIONS.get(precision, precision)),
                     ('Run on', BACKENDS.get(solver_backend(self.spec), solver_backend(self.spec))),
                     ('Grid', solver_grid(self.spec, physics_spec))]
            if (name, role) in plain_roles:
                facts.append(('Note', "the direct solver's stored factors for this study do not fit in memory, so "
                                      'the Automatic solver of the other studies runs instead'))
            facts += _settings_facts(solver_type, resolved.values)
            self._add(key, 'solver', solver_row, (start + index, start + index + 1), solver_type.label,
                      f"{name} · {SOLVER_ROLES.get(role, role).lower()}"
                      + ('' if resolved.node else ' · Automatic'), facts, after=(f'materials:{mesh_name}',))
        physics_type = self._physics_type(physics_spec)
        features = [feature for feature in physics_spec.features if feature.enabled]
        facts = [('Type', self._physics_label(physics_spec)), ('Mesh', mesh_name),
                 ('Steps', f'every {physics_spec.every} time steps') if physics_spec.every not in (1, None) else
                 ('Steps', 'every time step'),
                 ('Features', ', '.join(f'{feature.name} ({_feature_label(physics_type, feature)})'
                                        for feature in features) or 'none')]
        disabled = [feature.name for feature in physics_spec.features if not feature.enabled]
        if disabled:
            facts.append(('Disabled features', ', '.join(disabled)))
        if not self.spec.study.solves(name):
            facts.append(('Study role', 'background physics (not in the solved physics list)'))
        self._add(f'physics:{name}', 'physics', physics_row, (start, end), f'{name}',
                  f'{self._physics_label(physics_spec)} · {len(features)} features', facts,
                  after=tuple(solver_keys) or (f'materials:{mesh_name}',))

    def add_couplings_step(self, lanes, physics_keys):
        couplings = [coupling for coupling in self.spec.couplings if coupling.enabled]
        facts = [(coupling.name, f'{coupling.source} -> {coupling.target} ({coupling.type})') for coupling in couplings]
        disabled = [coupling.name for coupling in self.spec.couplings if not coupling.enabled]
        if disabled:
            facts.append(('Disabled', ', '.join(disabled)))
        self._add('couplings', 'couplings', self._row('couplings'), (0.0, lanes),
                  'Couplings and run set-up', f'{len(couplings)} couplings' if couplings else 'no couplings',
                  facts, after=tuple(physics_keys) or ('model',))

    def add_study_steps(self, parameters, lanes, run_time):
        spec = self.spec
        try:
            study_type = self.registry.study_type(spec.study.type)
            counts = study_counts(spec, parameters, self.registry)
        except (KeyError, ValueError, TypeError) as exc:   # unknown type / bad settings: validation reports them
            study_type, counts, problem = None, None, str(exc)
        else:
            problem = ''
        label = study_type.label if study_type is not None else str(spec.study.type)
        count_facts = [(name, f'{value:.6g}' if isinstance(value, float) else str(value))
                       for name, value in sorted((counts.counts if counts is not None else {}).items())]
        steps = _study_steps(spec, study_type, counts, run_time, self.registry)
        if problem:
            steps = [(label, '', f'The study cannot be described: {problem}', [])]
        previous = 'couplings'
        for index, (title, subtitle, explanation, facts) in enumerate(steps):
            key = f'study:{index}'
            all_facts = list(facts) + ([('Study', label)] if index == 0 else [])
            if index == 0:
                all_facts += [(f'count: {name}', text) for name, text in count_facts]
            self._add(key, 'study', self._row('study', 'Study' if index == 0 else ''), (0.0, lanes), title, subtitle,
                      all_facts, after=(previous,), explanation=explanation)
            previous = key
        self.last_study = previous

    def add_output_step(self, lanes):
        study = self.spec.study
        stored = ', '.join(str(name) for name in study.stored_fields) or 'every field (none chosen)'
        facts = [('Stored fields', stored), ('Derived values', str(len(self.spec.derived_values))),
                 ('Analytic curves', str(len(self.spec.analytic_curves))),
                 ('Derived curves', str(len(self.spec.derived_curves)))]
        self._add('output', 'output', self._row('output'), (0.0, lanes), 'Results', 'snapshots, derived values, files',
                  facts, after=(self.last_study,))

    def add_unplaced_step(self, lanes):
        """The 'unplaced' step only when an entry landed there (filled by _target before)."""
        if 'unplaced' in self.steps:
            step = self.steps['unplaced']
            if step['row'] < 0:
                step['row'] = self._row('unplaced')
                step['lane_end'] = float(lanes)

    # estimate placement

    def place_memory(self, memory):
        groups = (('kept', ((label, size, '') for label, size in memory.items)),
                  ('run', ((label, size, '') for label, size in memory.run_items)),
                  ('transient', ((label, size, phase) for phase, label, size in memory.transient_items)),
                  ('external', ((label, size, '') for label, size in memory.external_items)),
                  ('external_transient', ((label, size, phase)
                                          for phase, label, size in memory.external_transient_items)),
                  ('host', ((label, size, '') for label, size in memory.host_items)))
        for group, entries in groups:
            for label, size, phase in entries:
                key, short = self._memory_step(label)
                self._target(key)['memory'].append(MemoryEntry(group, short, int(size),
                                                               self._memory_step(phase)[1] if phase else ''))

    def place_time(self, items, source):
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
                key, short = f'physics:{match.group(1)}', _physics_rest(match, label)
            elif coupling:
                key, short = 'couplings', label
            else:
                key, short = 'unplaced', label
            self._target(key)['not_estimated'].append(short)

    def place_measured(self, build_record, study_summary, used) -> list:
        """Book the build ledger stages and the time_check of a run; returns notes on what could not be matched."""
        notes = []
        stages = {}
        for owner, size in _record_value(build_record, 'gpu_breakdown') or ():
            stages.setdefault(str(owner), [None, None])[0] = int(size)
        for owner, seconds in _record_value(build_record, 'stage_seconds') or ():
            stages.setdefault(str(owner), [None, None])[1] = float(seconds)
        for owner, (size, seconds) in stages.items():
            self._target(self._ledger_step(owner, used))['measured_stages'].append(MeasuredStage(owner, size, seconds))
        record = (study_summary or {}).get('time_check') if isinstance(study_summary, dict) else None
        if not record:
            if study_summary is not None:
                notes.append('The run recorded no time check (there was no machine speed profile when it ran): no '
                             'measured study times.')
            return notes
        by_label = {}
        for item in record.get('items') or ():
            by_label[item['label']] = item   # a multi-run check lists each run: the last run's record wins
        multi_run = False
        for step in self.steps.values():
            for index, entry in enumerate(step['time']):
                if entry.source != 'run':
                    continue
                found = by_label.get(entry.item.label)
                if found is None:
                    suffix = ': ' + entry.item.label
                    found = next((item for label, item in reversed(by_label.items()) if label.endswith(suffix)), None)
                    multi_run = multi_run or found is not None
                if found is not None:
                    step['time'][index] = replace(entry, measured=found)
        for group in record.get('groups') or ():
            seconds = group.get('measured_seconds')
            if seconds is None:
                continue
            target = self._target(self._group_step(group.get('group', 'study')))
            target['measured_study_seconds'] = (target['measured_study_seconds'] or 0.0) + float(seconds)
        if multi_run:
            notes.append('The study ran several times (sweep values, symmetry sectors or refinement levels): measured '
                         "counts are the last run's, measured study seconds per step add up every run.")
        return notes

    def place_measured_overheads(self, build_record, study_summary, used, several_runs) -> list:
        """Measure the 'build' and 'output' time entries as groups (each item gets its group's measured / estimated
        ratio, as time_check does for the run items): a mesh step's build items by the ledger's domain stage of that
        mesh (plus the element meshing for the memory check when only that mesh has build items), the model step's
        by the rest of the build's stage seconds (less the solver-timed work at build, which the run items price);
        the output items by the run's wall time outside its builds and study (one run only). Returns notes."""
        notes = []
        stage_seconds = {}
        for owner, seconds in _record_value(build_record, 'stage_seconds') or ():
            stage_seconds[str(owner)] = stage_seconds.get(str(owner), 0.0) + float(seconds)
        summary = study_summary if isinstance(study_summary, dict) else {}
        if stage_seconds:
            mesh_keys = [f'mesh:{name}' for name in used
                         if any(entry.source == 'build' for entry in self.steps.get(f'mesh:{name}', {}).get('time', ()))]
            meshed_for_check = stage_seconds.get(CHECK_MESHING_STAGE)
            mesh_seconds = {}
            for key in mesh_keys:
                name = key.split(':', 1)[1]
                seconds = stage_seconds.get(f'domain {name}' if len(used) > 1 else 'domain')
                if seconds is not None and meshed_for_check is not None and len(mesh_keys) == 1:
                    seconds += meshed_for_check
                if seconds is not None:
                    mesh_seconds[key] = seconds
                    self._measure_group(key, 'build', seconds)
            if meshed_for_check is not None and len(mesh_keys) > 1:
                notes.append('The element meshes made for the memory check are timed together: their seconds count '
                             "in the model step's build items, the meshes' own build items measure their domain "
                             'stages only.')
            rest = sum(stage_seconds.values()) - sum(mesh_seconds.values())
            check = summary.get('time_check') or {}
            if check.get('seconds_at_build') is not None and not several_runs:
                rest -= float(check['seconds_at_build'])
            elif any(entry.source == 'build' for entry in self.steps['model']['time']):
                notes.append("The model step's measured build items include the solver work done at build "
                             '(factorisations in finalize), which the solver steps also count: only the summary of a '
                             'Compute of one run separates it.')
            self._measure_group('model', 'build', max(rest, 0.0))
        output_seconds = None if several_runs else _output_seconds(summary)
        if output_seconds is not None and 'output' in self.steps:
            self._measure_group('output', 'output', output_seconds)
            self.steps['output']['measured_stages'].append(
                MeasuredStage('run time outside the build and the study', None, output_seconds))
        return notes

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
            count = item.counts()[1]
            entries[index] = replace(entry, measured={
                'label': item.label, 'unit': item.unit, 'count_kind': item.count_kind, 'predicted_count': count,
                'measured_count': None, 'count_ratio': None, 'predicted_seconds_per_unit': item.seconds_per_unit,
                'unit_ratio': ratio, 'group': f'{source}: {key}',
                'measured_seconds_per_unit': (item.seconds_per_unit or 0.0) * ratio})

    def _ledger_step(self, owner, used):
        """Step key of a build memory-ledger owner (model.builder: per-mesh owners end in ' <mesh>' with several
        meshes)."""
        base, mesh = owner, (used[0] if used else None)
        if len(used) > 1:
            for name in used:
                if owner.endswith(' ' + name):
                    base, mesh = owner[:-len(name) - 1], name
                    break
        if base == 'domain' and f'mesh:{mesh}' in self.steps:
            return f'mesh:{mesh}'
        if ((base in ('materials', 'subpixel geometry') or base.startswith(("material arrays '", "material update '")))
                and f'materials:{mesh}' in self.steps):
            return f'materials:{mesh}'
        match = re.match(r"^solver '([^'.]+)\.([^']+)'$", owner)
        if match:
            key = self.solver_keys.get((match.group(1), match.group(2)))
            if key is not None:
                return key
            if f'physics:{match.group(1)}' in self.steps:
                return f'physics:{match.group(1)}'
        match = re.match(r"^(?:physics '([^']+)'(?: finalize)?|feature '([^'/]+)/.*')$", owner)
        if match and f'physics:{match.group(1) or match.group(2)}' in self.steps:
            return f'physics:{match.group(1) or match.group(2)}'
        if owner.startswith("coupling '") or owner in ('runner prepare', 'build temporaries freed', 'other (untracked)'):
            return 'couplings'
        if owner.startswith(('validation', 'parameters, geometry', 'element meshes')):
            return 'model'
        return 'unplaced'

    def _group_step(self, group):
        """Step key of a time_check seconds group ('a / b / c' counter path; 'study' = the untimed rest)."""
        if group == 'study':
            return 'study:0'
        path = group.split(' / ')
        if len(path) >= 2 and path[0] == 'solvers':
            if len(path) >= 4 and path[2] == 'roles' and (path[1], path[3]) in self.solver_keys:
                return self.solver_keys[(path[1], path[3])]
            if f'physics:{path[1]}' in self.steps:
                return f'physics:{path[1]}'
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
        if label.startswith(_MODEL_PREFIXES):
            mesh = mesh if mesh is not None else self._default_mesh()
            if mesh is not None and f'materials:{mesh}' in self.steps:
                return f'materials:{mesh}', label
        if label.startswith('grid transfer '):
            return 'couplings', label
        return 'unplaced', label if mesh is None else f"mesh '{mesh}': {label}"

    def _time_step(self, item, source):
        """(step key, label without its prefix) of a TimeItem."""
        label = item.label
        if source == 'output':
            return 'output', label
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
            path = tuple(item.counter or item.seconds_counter or ())
            if len(path) >= 4 and path[0] == 'solvers' and path[2] == 'roles' and path[1] == physics:
                key = self.solver_keys.get((physics, path[3]))
                if key is not None:
                    return key, short
            return f'physics:{physics}', short
        return 'unplaced', label

    def _default_mesh(self):
        return self.spec.meshes[0].name if self.spec.meshes else None

    def _physics_type(self, physics_spec):
        try:
            return self.registry.physics_type(physics_spec.type)
        except KeyError:
            return None

    def _physics_label(self, physics_spec):
        physics_type = self._physics_type(physics_spec)
        return physics_type.label if physics_type is not None else str(physics_spec.type)


def _several_runs(spec) -> bool:
    """True when a study builds and runs more than once (sweep, estimation, refinement levels, parity sectors): its run
    summary sums the runs, so per-run estimates are not compared with it."""
    study = spec.study
    settings = study.settings if isinstance(study.settings, dict) else {}
    return (study.sweep is not None or study.estimation is not None or study.adaptation is not None
            or bool(settings.get('parity_sectors')))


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


def _record_value(record, name):
    """Attribute or dict entry `name` of a build record (BuildSummary or its dict), None when absent."""
    if record is None:
        return None
    if isinstance(record, dict):
        return record.get(name)
    return getattr(record, name, None)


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
    """('setting: <label>', value) of every resolved solver value, in the type's Param order."""
    facts, seen = [], set()
    for param in solver_type.params:
        if param.name in values:
            seen.add(param.name)
            facts.append((f'setting: {param.label or param.name}', _value_text(values[param.name], param.unit)))
    for name in sorted(set(values) - seen):   # resolved extras (an auto back end's choice)
        facts.append((f'resolved: {name}', _value_text(values[name], '')))
    return facts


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


# --- study steps ----------------------------------------------------------------------------------------------------

_BACKGROUND = ('Background stage', 'stationary solve of the physics the study does not solve itself',
               'Physics the study does not solve itself are solved first as steady-state (stationary) problems, then '
               'every coupling from them applies once.', [])
_PHYSICS_DRIVES = ('Optical drives', 'drives built from the solved optics, one per scan position',
                   'After the background stage and the static states, the drives of every solved physics are built '
                   'from the solved optics (Brillouin scattering: one more optical solve per scan position, reusing '
                   'the prepared solver, and the optical forces on the solid from it). The run-time and memory items '
                   'of the drives are listed at the solid physics, the scan solves at the optics.', [])


def _study_steps(spec, study_type, counts, run_time, registry):
    """[(title, subtitle, explanation, facts)] of the study run (the study module's own order)."""
    if study_type is None:
        return [(str(spec.study.type), '', 'Unknown study type.', [])]
    name = study_type.name
    values = counts.counts if counts is not None else {}
    background = [_BACKGROUND] if study_type.background_study and _has_background(spec, registry, name) else []
    if name == TIME_DEPENDENT_STUDY:
        duration = values.get('duration')
        dt = run_time.dt_limit if run_time is not None else math.inf
        ticks = (f'{int(round(duration / dt)):,} time steps of {dt:.4g} s' if duration and math.isfinite(dt) and dt > 0
                 else f'{duration:.4g} s' if duration else '')
        return [('Time loop', ticks,
                 'Runs in chunks of about 0.1 s of real time. In each time step the couplings apply, every physics '
                 'advances (a physics with "every n" on every n-th step; steady-state physics re-solve when their '
                 'inputs change), probes record, and snapshots are taken at the output times.',
                 [('Duration', f'{duration:.6g} s')] if duration else []),
                ('Flush', 'steady-state physics solve once more',
                 'Steady-state solves still pending run once at the end, also after a cancel.', [])]
    if name == STATIONARY_STUDY:
        return [('Stationary solve', 'every physics, repeated until consistent',
                 'Every physics solves in order and the couplings apply; when the couplings form a loop, the solves '
                 'repeat until the relative change falls below the tolerance.', [])]
    if name == FREQUENCY_DOMAIN_STUDY:
        points = values.get('harmonic_points')
        return background + [
            ('Pulsed harmonic physics', 'time-stepped physics only, if any',
             'Time-harmonic physics solved by time stepping run one short broadband pulse until the energy in the '
             'domain has decayed; no coupling applies during the pulse.', []),
            ('Wavelength loop', f'{points} wavelengths' if points else '',
             'For each wavelength every time-harmonic physics solves in order and one snapshot '
             "'lambda = <nm> nm' is kept; the last wavelength stays loaded. When a coupling reads a time-harmonic "
             'physics, every physics re-solves per wavelength instead.', [])]
    if name == MODE_ANALYSIS_STUDY:
        return background + [('Mode solve', '', 'Every mode physics finds its modes, then one snapshot per mode '
                                                "('mode k: n_eff = ...').", [])]
    if name == EIGENFREQUENCY_STUDY:
        pairs = values.get('eigenpairs')
        return background + [
            ('Eigen solve', f'{pairs} resonances' if pairs else '',
             'An optional prestress solve, then the search for the requested resonances (a number of them, near a '
             'target or in a band): the eigenvalue solver prepares the system once around the target frequency, '
             'then iterates until the resonances converge.', []),
            ('Resonance snapshots', '', "One snapshot per resonance ('resonance k: lambda = ..., Q = ...'); "
                                        'resonance 1 stays loaded.', [])]
    if name == FREQUENCY_RESPONSE_STUDY:
        points = values.get('harmonic_points')
        drives = [_PHYSICS_DRIVES] if _has_physics_drives(spec) else []
        return background + drives + [('Frequency loop', f'{points} frequencies' if points else '',
                              'One driven solve per frequency (or a faster reduced or modal sweep where chosen) and '
                              'one snapshot per frequency.', [])]
    if name == OPTIMIZATION_STUDY:
        iterations = values.get('iterations')
        return [('Optimization loop', f'up to {iterations} iterations' if iterations else '',
                 'A gradient-based optimiser (L-BFGS-B) changes the material densities of the design region: each '
                 'evaluation writes them into the permittivity, solves every frequency-domain optics physics and gets '
                 'the gradient from one extra (adjoint) solve; one snapshot per accepted iteration.', [])]
    if name == OPTOMECHANICS_STUDY:
        return background + [('Mechanical and optical solves', '',
                              'Mechanical resonances and the optical modes or resonances of the physics the coupling '
                              'feature names, then the optomechanical coupling strength g0 of each pair.', [])]
    if name == THERMAL_NOISE_STUDY:
        return background + [('Thermal noise', '', 'Mode solve of the optics and the heat response that weighs the '
                                                   'thermal fluctuations into the noise spectra.', [])]
    if name == NONLINEAR_STUDY:
        return background + [('Harmonic balance', '', "Newton's method on the coupled frequency components until "
                                                      'the remaining error is below the tolerance.', [])]
    return background + [(study_type.label, '', (study_type.summary or study_type.description)
                          + ' (The solve flow has no detailed step list for this study type.)', [])]


def _has_physics_drives(spec):
    """True when a physics has an enabled feature whose drive the frequency_response study binds after its background
    stage (solver_hooks.PhysicsDriveSolver: definition_helpers.PHYSICS_DRIVE_FEATURES)."""
    return any(feature.enabled and feature.type in PHYSICS_DRIVE_FEATURES
               for physics_spec in spec.physics for feature in physics_spec.features)


def _has_background(spec, registry, study_name):
    """True when a physics runs as background in the study (not listed as solved, or its type does not list it)."""
    for physics_spec, physics_type in known_physics(spec, registry):
        if not spec.study.solves(physics_spec.name) or study_name not in physics_type.supported_studies:
            return True
    return False


# --- loops and totals -----------------------------------------------------------------------------------------------

def _loops(spec, builder):
    """FlowLoops of the repetitions around the build / study rows."""
    study = spec.study
    first_build = builder.row_of_kind.get('mesh', builder.row_of_kind['couplings'])
    first_study = builder.row_of_kind['study']
    last_study = builder.steps[builder.last_study]['row']
    loops = []
    settings = study.settings if isinstance(study.settings, dict) else {}
    if settings.get('parity_sectors'):
        loops.append(FlowLoop('Parity sectors', 'one build and run per symmetric / antisymmetric combination of the '
                                                'mirror faces, merged into one summary', first_build, last_study))
    if study.adaptation is not None:
        loops.append(FlowLoop('Mesh refinement', f'up to {study.adaptation.max_levels} refinement levels: the model '
                                                 'is rebuilt on each refined mesh', first_build, last_study))
    if study.sweep is not None:
        try:
            count = len(study.sweep.point_values())
        except (TypeError, ValueError):
            count = None
        reuse = getattr(study.sweep, 'reuse_build', False) is True
        what = f'{count} values of {study.sweep.parameter}' if count is not None else f'values of {study.sweep.parameter}'
        loops.append(FlowLoop('Parameter sweep', f'{what}: ' + ('one build, the study reruns per value' if reuse
                                                                else 'a build and a run per value'),
                              first_study if reuse else first_build, last_study))
    if study.estimation is not None:
        loops.append(FlowLoop('Parameter estimation', f'up to {estimation_runs(spec)} study runs of the search',
                              first_build, last_study))
    return tuple(loops)


def _totals(spec, backend, memory, run_time, overheads, study_time, build_record=None, study_summary=None):
    """(name, estimate text, measured text or None) rows of the totals; measured from the build record (BuildSummary
    or dict) and the run summary (run_memory, external_memory, time_check, study_seconds)."""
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
            build_peak = _record_value(build_record, 'gpu_peak_bytes')
            # after a run: the pool's high-water mark (build or run, whichever is larger) + the factors outside it
            device_peak = (None if not isinstance(run_memory, (int, float))
                           else max(int(run_memory), int(build_peak or 0)) + int(external or 0))
            totals.append(('Graphics card memory at the peak', format_bytes(memory.device_peak),
                           measured_bytes(device_peak)))
            totals.append(('  kept from the build', format_bytes(memory.gpu_steady),
                           measured_bytes(_record_value(build_record, 'session_gpu_bytes'))))
            totals.append(('  build high-water mark', format_bytes(memory.gpu_build_peak),
                           measured_bytes(_record_value(build_record, 'gpu_peak_bytes'))))
            totals.append(('  kept + added by the study', format_bytes(memory.gpu_steady + memory.gpu_run),
                           measured_bytes(run_memory)))
            if memory.external_peak or external:
                totals.append(('  direct-solver factors (outside the memory pool)', format_bytes(memory.external_peak),
                               measured_bytes(external)))
            if memory.host:
                totals.append(('Processor memory', format_bytes(memory.host), None))

    def span(estimate):
        text = format_seconds(estimate.seconds_guess)
        if estimate.has_guess:
            text += f' ({format_seconds(estimate.seconds_low)} - {format_seconds(estimate.seconds_high)})'
        return text + estimate.outdated_text()
    check = summary.get('time_check') or {}
    several_runs = _several_runs(spec)
    if run_time is not None:
        totals.append(('Run time of one study run', span(run_time),
                       None if several_runs else measured_seconds(check.get('study_seconds', summary.get('study_seconds')))))
    if study_time is not None:   # every sweep value / sector / estimation run (equals one run otherwise)
        totals.append(('Run time of the whole study', span(study_time), measured_seconds(summary.get('study_seconds'))))
    # one build / one run's output, like the estimates (several runs: the last build; output only for one run)
    for source, label, measured in (('build', 'Build of one run (generic guesses)', _build_stage_seconds(build_record)),
                                    ('output', 'Output overhead',
                                     None if several_runs else _output_seconds(summary))):
        estimate = (overheads or {}).get(source)
        if estimate is not None or measured is not None:
            totals.append((label, span(estimate) if estimate is not None else '—', measured_seconds(measured)))
    if several_runs and summary.get('build_seconds_total') is not None:
        totals.append(('Build time of every build of the study', '—', measured_seconds(summary['build_seconds_total'])))
    return tuple(totals)
