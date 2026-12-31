"""CPU memory estimates made before a build (E8): MemoryEstimate, combine and the shared per-cell counters.
Pure Python (no cupy): GUI-thread safe. Physics / feature estimators count their own allocations from the code."""
import re
from dataclasses import dataclass, replace

FLOAT32_BYTES = 4
FLOAT64_BYTES = 8
COMPLEX64_BYTES = 8
COMPLEX128_BYTES = 16
INT32_BYTES = 4
INT64_BYTES = 8
BOOL_BYTES = 1
# One CSR entry of a complex128 sparse matrix: value + int32 column index.
COMPLEX128_CSR_ENTRY_BYTES = COMPLEX128_BYTES + INT32_BYTES
FLOAT64_CSR_ENTRY_BYTES = FLOAT64_BYTES + INT32_BYTES
# Run phases (transient_items) the studies measure around their hook calls (model.study.measured_phase): an estimator
# naming one of these must book exactly the arrays of that hook call (eigen solve: solve_eigenfrequencies* /
# solve_modes; select resonance: select_resonance)
EIGEN_SOLVE_PHASE = 'eigen solve'
SELECT_RESONANCE_PHASE = 'select resonance'
# run phases of diffusion_system_estimate whose temporaries re-assemble the system (its solve method's assembly step:
# fem.diffusion.diffusion_item_groups)
REASSEMBLY_PHASE = 're-assembly'
CAPACITY_REFRESH_PHASE = 'capacity refresh'
# Label tag of an item a solver job (PhysicsType.solver_roles key) holds: its factor, Krylov / Arnoldi work, preconditioner
# (solver_item); the solve flow books tagged items at that job's box (model sub file "Solve flow")
SOLVER_ITEM_PREFIX = "solver '{role}': "
_SOLVER_ITEM = re.compile(r"^solver '([^']+)': (.*)$", re.S)
# what the labels of factor items on element meshes say of the fill (MemoryEstimate.with_bounded_fill)
_COUNTED_FILL = re.compile(r'(?:FEM )?counted fill|counted on the built mesh|counted nested dissection')
_FACTOR = re.compile(r'\bfactors?\b|\bL and U\b|\bresonance search\b')
# MemoryEstimate.peak_items labels of the device bytes no item lists: the build's temporaries on top of the kept
# arrays, and the largest factorisation's bytes on top of its factor (external_extra)
BUILD_TEMPORARIES_LABEL = 'build temporaries (build caches and the largest build step)'
FACTORISATION_EXTRA_LABEL = 'direct-solver factorisation, on top of its factor'


def solver_item(role, label) -> str:
    """Label of a memory item held by the solver job `role` of the estimated physics."""
    return SOLVER_ITEM_PREFIX.format(role=role) + label


def solver_items(role, items) -> list:
    """(label, bytes) or (phase, label, bytes) items with their labels tagged by solver_item(role, ...)."""
    return [(solver_item(role, item[0]), item[1]) if len(item) == 2 else (item[0], solver_item(role, item[1]), item[2])
            for item in items]


def solver_item_of(label) -> tuple:
    """(role, item label) of a solver_item label; ('', label) of any other."""
    match = _SOLVER_ITEM.match(str(label))
    return (match.group(1), match.group(2)) if match else ('', label)


def phase_before_items(phase_bytes, later_bytes) -> int:
    """Bytes to book for a transient phase that runs before run items of later_bytes exist (a single solve's assembly
    before its factor): run items + the largest phase then stay the true peak, max(early + phase, all + other phases)."""
    return max(int(phase_bytes) - int(later_bytes), 0)


def phase_totals(transient_items) -> dict:
    """{phase: summed bytes} of (phase, label, bytes) items."""
    totals = {}
    for phase, _, size in transient_items:
        totals[phase] = totals.get(phase, 0) + int(size)
    return totals


def largest_phase(transient_items) -> tuple:
    """(phase, bytes) of the run phase whose transient items sum largest (('', 0) without any)."""
    return max(phase_totals(transient_items).items(), key=lambda entry: entry[1], default=('', 0))


@dataclass(frozen=True)
class RoomSized:
    """A run or transient item (label) a solver sizes to the free memory at run time (line-block chunks, wavelength
    batches): booked for the smallest size that runs (what the budget check needs); the run check takes units =
    min(max_units, room_fraction x room // unit_bytes) as the solver does, units x unit_bytes from 2 units on (the
    items in `replaces`, alive only without a batch, then drop out)."""
    label: str
    unit_bytes: int
    max_units: int
    room_fraction: float
    replaces: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, 'label', str(self.label))
        object.__setattr__(self, 'unit_bytes', int(self.unit_bytes))
        object.__setattr__(self, 'max_units', int(self.max_units))
        object.__setattr__(self, 'room_fraction', float(self.room_fraction))
        object.__setattr__(self, 'replaces', tuple(str(label) for label in self.replaces))
        if self.unit_bytes <= 0 or self.max_units < 1 or not 0.0 < self.room_fraction <= 1.0:
            raise ValueError(f'RoomSized {self.label!r}: needs unit_bytes > 0, max_units >= 1 and room_fraction in '
                             f'(0, 1], got {self.unit_bytes}, {self.max_units}, {self.room_fraction}')

    def units(self, room_bytes) -> int:
        """Units the solver takes with room_bytes free (line_block.LineBlockSolver.chunk_size's rule)."""
        return max(1, min(self.max_units, int(self.room_fraction * max(int(room_bytes), 0) // self.unit_bytes)))

    def labelled(self, prefix):
        """Copy with its labels prefixed as MemoryEstimate.labelled does."""
        return replace(self, label=f'{prefix}: {self.label}',
                       replaces=tuple(f'{prefix}: {label}' for label in self.replaces))


@dataclass(frozen=True)
class MemoryEstimate:
    """Estimated bytes: device (cupy pool) kept by the build (gpu_steady), its build high-water mark (gpu_build_peak,
    >= gpu_steady), device the study adds while it runs (gpu_run = run_items, kept once allocated, + the largest phase of
    transient_items ((phase, label, bytes): freed when the phase ends; phases never overlap), never seen by the build
    ledger), device outside the pool (gpu_external: cuDSS factors alive through the run, external_transient_items:
    factors alive only in one run phase, + external_extra: the largest factorisation's peak on top), host (CPU
    factorisations, analyses); items / host_items / run_items / external_items = ((label, bytes), ...); a label of
    memory a solver job holds carries solver_item's tag. methods: the core.solve_method.SolveMethod of each physics
    that declares its solve steps (from_items checks their item labels; the solve flow draws them). room_sized: the
    RoomSized run / transient items (booked at their smallest size; at_room: as the run sizes them)."""
    gpu_steady: int = 0
    gpu_build_peak: int = 0
    host: int = 0
    items: tuple = ()
    host_items: tuple = ()
    gpu_run: int = 0
    run_items: tuple = ()
    transient_items: tuple = ()
    gpu_external: int = 0
    external_extra: int = 0
    external_items: tuple = ()
    external_transient_items: tuple = ()
    methods: tuple = ()
    room_sized: tuple = ()
    host_search: int = 0   # share of host that lives only in this part's own eigen search (combine: the largest one)

    def __post_init__(self):
        object.__setattr__(self, 'methods', tuple(self.methods))
        object.__setattr__(self, 'room_sized', tuple(self.room_sized))
        object.__setattr__(self, 'gpu_steady', int(self.gpu_steady))
        object.__setattr__(self, 'gpu_build_peak', max(int(self.gpu_build_peak), int(self.gpu_steady)))
        for name in ('host', 'gpu_run', 'gpu_external', 'external_extra', 'host_search'):
            object.__setattr__(self, name, int(getattr(self, name)))
        for name in ('items', 'host_items', 'run_items', 'external_items'):
            object.__setattr__(self, name, tuple((str(label), int(size)) for label, size in getattr(self, name)))
        for name in ('transient_items', 'external_transient_items'):
            object.__setattr__(self, name, tuple((str(phase), str(label), int(size))
                                                 for phase, label, size in getattr(self, name)))

    @classmethod
    def from_items(cls, items=(), build_extra=0, host_items=(), run_items=(), transient_items=(), external_items=(),
                   external_extra=0, external_transient_items=(), methods=(), room_sized=(), host_search_labels=()):
        """Estimate whose gpu_steady / host / gpu_external are the sums of the items (zero-byte items dropped), gpu_run
        = run_items + the largest transient phase; gpu_build_peak = gpu_steady + build_extra, the transient device bytes
        of this part's own build step; external_extra = the transient cuDSS bytes of its largest factorisation;
        external_transient_items ((phase, label, bytes)): factors alive only in that run phase (a factor alive in
        several phases is listed once per phase). methods (core.solve_method.SolveMethod): the solve steps over these
        items; a step naming a label no item here has raises, zero-byte items leave the steps too. room_sized
        (RoomSized): each names a run or transient item here (ValueError otherwise; dropped with a zero-byte item).
        host_search_labels: the host items released when the part's own eigen search ends (its factor and basis)."""
        groups = [list(group) for group in (items, host_items, run_items, external_items)]
        phase_groups = [list(group) for group in (transient_items, external_transient_items)]
        given = ({str(label) for group in groups for label, _ in group}
                 | {str(label) for group in phase_groups for _, label, _ in group})
        for method in methods:
            unknown = [label for label in method.labels() if label not in given]
            if unknown:
                raise ValueError('solve method: its steps name memory items the estimate does not book: '
                                 + '; '.join(unknown))
        run_given = ({str(label) for label, _ in run_items} | {str(label) for _, label, _ in transient_items})
        for entry in room_sized:
            unknown = [label for label in (entry.label, *entry.replaces) if label not in run_given]
            if unknown:
                raise ValueError('room-sized item: names no run or transient item of the estimate: '
                                 + '; '.join(unknown))
        items, host_items, run_items, external_items = (
            tuple((label, int(size)) for label, size in group if int(size) > 0) for group in groups)
        transient_items, external_transient_items = (
            tuple((phase, label, int(size)) for phase, label, size in group if int(size) > 0)
            for group in phase_groups)
        kept = ({str(label) for group in (items, host_items, run_items, external_items) for label, _ in group}
                | {str(label) for group in (transient_items, external_transient_items) for _, label, _ in group})
        steady = sum(size for _, size in items)
        return cls(steady, steady + max(int(build_extra), 0), sum(size for _, size in host_items), items, host_items,
                   sum(size for _, size in run_items) + largest_phase(transient_items)[1], run_items, transient_items,
                   sum(size for _, size in external_items), max(int(external_extra), 0), external_items,
                   external_transient_items, tuple(method.with_items(kept) for method in methods),
                   tuple(replace(entry, replaces=tuple(label for label in entry.replaces if label in kept))
                         for entry in room_sized if entry.label in kept),
                   sum(size for label, size in host_items if label in set(host_search_labels)))

    @property
    def build_extra(self) -> int:
        """Transient device bytes on top of gpu_steady during the build."""
        return self.gpu_build_peak - self.gpu_steady

    @property
    def gpu_peak(self) -> int:
        """Pool high-water mark of build and run: max(gpu_build_peak, gpu_steady + gpu_run)."""
        return max(self.gpu_build_peak, self.gpu_steady + self.gpu_run)

    @property
    def external_peak(self) -> int:
        """Device bytes outside the pool at their high-water mark: gpu_external + the largest phase of
        external_transient_items + external_extra."""
        return (self.gpu_external + max(phase_totals(self.external_transient_items).values(), default=0)
                + self.external_extra)

    @property
    def device_peak(self) -> int:
        """Device high-water mark the GPU budget is checked against: the build peak, or steady + run items + per run
        phase its pool transients and the factors alive in it (the largest phase), + the run-long factors and
        external_extra."""
        return max(self.gpu_build_peak, self._run_peak()) + self.gpu_external + self.external_extra

    @property
    def run_peak_phase(self) -> str:
        """The run phase device_peak counts: its pool transients + phase-bound factors sum largest (the first of equal
        ones; '' without phases)."""
        pool, external = phase_totals(self.transient_items), phase_totals(self.external_transient_items)
        return max(dict.fromkeys((*pool, *external)), key=lambda phase: pool.get(phase, 0) + external.get(phase, 0),
                   default='')

    def _run_peak(self) -> int:
        """gpu_steady + the run items + the run_peak_phase's pool transients and phase-bound factors."""
        phase = self.run_peak_phase
        return (self.gpu_steady + sum(size for _, size in self.run_items)
                + sum(size for name, _, size in self.transient_items + self.external_transient_items if name == phase))

    @property
    def peak_in_build(self) -> bool:
        """True when device_peak is reached in the build (its high-water mark above the run's), not in the study."""
        return self.gpu_build_peak > self._run_peak()

    def peak_items(self) -> tuple:
        """(label, bytes) device items alive at device_peak, summing to it (from_items / combine totals): kept items,
        run-long factors, run + run_peak_phase (peak_in_build: BUILD_TEMPORARIES_LABEL), FACTORISATION_EXTRA_LABEL."""
        if self.peak_in_build:
            pool_items = self.items + ((BUILD_TEMPORARIES_LABEL, self.build_extra),)
        else:
            phase = self.run_peak_phase
            pool_items = self.items + self.run_items + tuple(
                (label, size) for name, label, size in self.transient_items + self.external_transient_items
                if name == phase)
        extra = ((FACTORISATION_EXTRA_LABEL, self.external_extra),) if self.external_extra else ()
        return pool_items + self.external_items + extra

    def widest_searches(self) -> list:
        """[(owner, WidestSearch)] of the eigen searches that may repeat themselves (not in the totals)."""
        return [(method.owner, method.widest) for method in self.methods if method.widest is not None]

    def at_room(self, room_bytes):
        """Copy with every room_sized item as its solver sizes it when room_bytes of pool room are free before the run
        (the budget less what other sessions hold): the room it sees is what the steady arrays, the run-long external
        factors and the other run items leave; room-sized run items take theirs in order (each then held), transient
        ones each from what all run items leave (phases never overlap). gpu_run follows; the rest is unchanged."""
        if not self.room_sized:
            return self
        sized = {entry.label: entry for entry in self.room_sized}
        room = (int(room_bytes) - self.gpu_steady - self.gpu_external
                - sum(size for label, size in self.run_items if label not in sized))
        resized, dropped = {}, set()
        for label, size in self.run_items:   # in order: each batch is held while the next one is sized
            entry = sized.get(label)
            if entry is not None:
                units = entry.units(room)
                resized[label] = units * entry.unit_bytes if units >= 2 else size
                room -= resized[label]
                if units >= 2:
                    dropped.update(entry.replaces)
        room += sum(size for label, size in self.run_items if label in dropped)   # released for the batch
        for _, label, size in self.transient_items:
            entry = sized.get(label)
            if entry is not None and label not in resized:
                units = entry.units(room)
                resized[label] = units * entry.unit_bytes if units >= 2 else size
                if units >= 2:
                    dropped.update(entry.replaces)

        def size_of(label, size):
            return 0 if label in dropped else resized.get(label, size)
        run_items = tuple((label, size_of(label, size)) for label, size in self.run_items)
        transient_items = tuple((phase, label, size_of(label, size)) for phase, label, size in self.transient_items)
        return replace(self, run_items=run_items, transient_items=transient_items,
                       gpu_run=sum(size for _, size in run_items) + largest_phase(transient_items)[1])

    def with_methods(self, methods, given=None):
        """Copy with the solve methods added, for an estimate combined from parts (which no single from_items
        checks): their steps keep only the labels booked here; with `given` (the labels of the zero-byte items the
        parts dropped), a step naming a label neither booked nor given raises."""
        booked = ({label for group in (self.items, self.host_items, self.run_items, self.external_items)
                   for label, _ in group}
                  | {label for group in (self.transient_items, self.external_transient_items) for _, label, _ in group})
        if given is not None:
            allowed = booked | {str(label) for label in given}
            unknown = [label for method in methods for label in method.labels() if label not in allowed]
            if unknown:
                raise ValueError('solve method: its steps name memory items the estimate does not book: '
                                 + '; '.join(unknown))
        return replace(self, methods=self.methods + tuple(method.with_items(booked) for method in methods))

    def labelled(self, prefix):
        """Copy with every item label (and transient phase) prefixed by '<prefix>: ', its methods' owner alike."""
        def prefixed(group):
            return tuple((f'{prefix}: {label}', size) for label, size in group)

        def phased(group):
            return tuple((f'{prefix}: {phase}', f'{prefix}: {label}', size) for phase, label, size in group)
        return replace(self, items=prefixed(self.items), host_items=prefixed(self.host_items),
                       run_items=prefixed(self.run_items), external_items=prefixed(self.external_items),
                       transient_items=phased(self.transient_items),
                       external_transient_items=phased(self.external_transient_items),
                       methods=tuple(method.labelled(prefix) for method in self.methods),
                       room_sized=tuple(entry.labelled(prefix) for entry in self.room_sized))

    def with_bounded_fill(self):
        """Copy whose labels of factors say that their fill is an upper bound, not counted (before the owner prefixes of
        labelled, as its methods' steps name the items)."""
        def text(label):
            named = _COUNTED_FILL.sub('upper bound of the fill', label)
            return f'{label} (upper bound of the fill)' if named == label and _FACTOR.search(label) else named
        groups = {name: tuple((*entry[:-2], text(entry[-2]), entry[-1]) for entry in getattr(self, name))
                  for name in ('items', 'host_items', 'run_items', 'external_items', 'transient_items',
                               'external_transient_items')}
        return replace(self, **groups, methods=tuple(method.with_texts(text) for method in self.methods),
                       room_sized=tuple(replace(entry, label=text(entry.label),
                                                replaces=tuple(map(text, entry.replaces)))
                                        for entry in self.room_sized))

    def as_dict(self) -> dict:
        """JSON-ready record (check.json memory_estimate): byte totals and the items, largest first."""
        def records(group):
            return [{'label': label, 'bytes': size} for label, size in sorted(group, key=lambda item: -item[1])]
        phase, phase_bytes = largest_phase(self.transient_items)
        return {'gpu_steady': self.gpu_steady, 'gpu_build_peak': self.gpu_build_peak, 'gpu_run': self.gpu_run,
                'gpu_peak': self.gpu_peak, 'gpu_external': self.gpu_external, 'external_extra': self.external_extra,
                'device_peak': self.device_peak, 'host': self.host,
                'host_search': self.host_search, 'items': records(self.items),
                'host_items': records(self.host_items), 'run_items': records(self.run_items),
                'transient_items': [{'phase': phase_name, 'label': label, 'bytes': size} for phase_name, label, size
                                    in sorted(self.transient_items, key=lambda item: -item[2])],
                'largest_phase': {'phase': phase, 'bytes': phase_bytes} if phase_bytes else None,
                'external_items': records(self.external_items),
                'external_transient_items': [{'phase': phase_name, 'label': label, 'bytes': size}
                                             for phase_name, label, size in sorted(self.external_transient_items,
                                                                                   key=lambda item: -item[2])],
                'external_peak': self.external_peak,
                'widest_searches': [{'owner': owner, 'passes': search.passes, 'eigenvalues': search.eigenvalues,
                                     'host': self.host + search.host_bytes,
                                     'device_peak': self.device_peak + search.device_bytes}
                                    for owner, search in self.widest_searches()],
                'room_sized': [{'label': entry.label, 'unit_bytes': entry.unit_bytes, 'max_units': entry.max_units}
                               for entry in self.room_sized]}


def combine(estimates, build_cache_bytes=0) -> MemoryEstimate:
    """Sum of parts built one after another: steady, host, run, external and items add; the build peak = total steady +
    the build caches alive during the whole build (build_cache_bytes) + the largest transient extra of a single part;
    transient run phases (pool and phase-bound factors) and the external factorisation extra: the largest of all parts
    (they never overlap); host_search, what a part's own eigen search holds and releases: the largest of all parts
    (one search runs at a time; host_items still lists them all); the parts' solve methods and room-sized items are
    kept."""
    estimates = list(estimates)
    steady = sum(estimate.gpu_steady for estimate in estimates)
    largest_extra = max((estimate.build_extra for estimate in estimates), default=0)
    largest_search = max((estimate.host_search for estimate in estimates), default=0)
    transient_items = tuple(item for estimate in estimates for item in estimate.transient_items)
    run_items = tuple(item for estimate in estimates for item in estimate.run_items)
    external_items = tuple(item for estimate in estimates for item in estimate.external_items)
    return MemoryEstimate(steady, steady + max(int(build_cache_bytes), 0) + largest_extra,
                          sum(estimate.host - estimate.host_search for estimate in estimates) + largest_search,
                          tuple(item for estimate in estimates for item in estimate.items),
                          tuple(item for estimate in estimates for item in estimate.host_items),
                          sum(size for _, size in run_items) + largest_phase(transient_items)[1],
                          run_items, transient_items,
                          sum(size for _, size in external_items),
                          max((estimate.external_extra for estimate in estimates), default=0), external_items,
                          tuple(item for estimate in estimates for item in estimate.external_transient_items),
                          tuple(method for estimate in estimates for method in estimate.methods),
                          tuple(entry for estimate in estimates for entry in estimate.room_sized), largest_search)


def grid_transfer_estimate(source_edges, target_edges, kind) -> tuple:
    """(nnz, bytes) of an S7.2 GridTransfer between two tensor grids: one float32 CSR matrix per axis (value + int32
    column per entry, int32 indptr per target row); edges = per-axis edge sequences (x, y[, z]) in one frame. kind
    'conservative': one entry per piece of the merged edges (overlap weights), 'interpolate': two per target cell."""
    if kind not in ('conservative', 'interpolate'):
        raise ValueError(f"grid transfer kind must be 'conservative' or 'interpolate', got {kind!r}")
    total_nnz, total_bytes = 0, 0
    for source, target in zip(source_edges, target_edges):
        n_target = len(target) - 1
        if kind == 'conservative':
            nnz = len({float(edge) for edge in source} | {float(edge) for edge in target}) - 1
        else:
            nnz = 2 * n_target
        total_nnz += nnz
        total_bytes += nnz * (FLOAT32_BYTES + INT32_BYTES) + (n_target + 1) * INT32_BYTES
    return total_nnz, total_bytes


def window_cell_count(mesh) -> int:
    """Physical-window cells of a MeshEstimate in the xy plane (PML cells excluded; 3D: per z layer, not times nz)."""
    sides = mesh.npml_sides
    return (int(mesh.nx) - sides['x_lo'] - sides['x_hi']) * (int(mesh.ny) - sides['y_lo'] - sides['y_hi'])


# what SuperLU allocates beside the factor (SRC/dmemory.c, sp_ienv.c as scipy builds it: panel 20, maxsuper = rowblk
# 200): int work arrays of 51 per row (iwork 2 x panel + 3 + NO_MARKER, xplore, xprune; etree, column ends of the
# permuted operator, inverse permutations, relaxed ends), dense and tempv of panel + 1 values per row; kept: 11 ints per
# row (xsup, supno, xlsub, xlusup, xusub, perm_r, perm_c; SuperLUOrdering's order and two column pointers); first
# lengths of its arrays = this x the stored entries of the operator, then x 1.5 each time one is full, the old one
# copied over
_SUPERLU_WORK_INTEGERS = 51
_SUPERLU_ROW_INTEGERS = 11
_SUPERLU_WORK_VALUES = 21
_SUPERLU_FIRST_LENGTH = 30
_SUPERLU_GROWTH = 1.5
_HEAP_KEPT_BYTES = 2 ** 26   # of freed arrays, by glibc: its trim threshold is at most 2 x 32 MiB


def superlu_host_bytes(triangle_entries, n_unknowns, entries, complex_values=True) -> int:
    """Host bytes of one SuperLU factorisation (float64 or complex128) of `entries` stored operator entries with this
    many counted entries in one factor triangle (diagonal included), at its peak: L and U (LU without symmetric storage,
    value + int32 row per entry: U's own subscripts and supernode rows), the kept copies of the operator
    (sparse_direct.SuperLUOrdering: its pattern, the permuted pattern, the gather; the values in the elimination order
    and as given for the check of the first solve) and the larger of the sorting of the kept order (48 B per stored
    entry) and what lives only while it factorises (work arrays, an array that grows beside its old copy, the heap the
    sorting leaves)."""
    if entries < n_unknowns:
        raise ValueError(f'superlu_host_bytes: {entries:g} stored entries in {n_unknowns:g} rows (entries per row?)')
    n_unknowns, entries = max(int(n_unknowns), 1), float(entries)
    value_bytes = COMPLEX128_BYTES if complex_values else FLOAT64_BYTES
    triangle = max(float(triangle_entries), float(n_unknowns))
    length, copied = _SUPERLU_FIRST_LENGTH * max(entries, 1.0), 0.0
    while length < triangle:   # both triangles fill alike: at the last growth `length` of each, one of them twice
        copied, length = length, length * _SUPERLU_GROWTH
    growing = max(3.0 * copied - 2.0 * triangle, 0.0) * (value_bytes + INT32_BYTES)
    work = n_unknowns * (_SUPERLU_WORK_INTEGERS * INT32_BYTES + _SUPERLU_WORK_VALUES * value_bytes)
    sorting = 48.0 * entries
    return int((2.0 * triangle - n_unknowns) * (value_bytes + INT32_BYTES)
               + _SUPERLU_ROW_INTEGERS * INT32_BYTES * n_unknowns + (4 * INT32_BYTES + 2 * value_bytes) * entries
               + max(work + growing + min(sorting, _HEAP_KEPT_BYTES), sorting))


def superlu_copy_bytes(triangle_entries, n_unknowns, complex_values=True) -> int:
    """Host bytes of the CSC copies of L and U that scipy builds and keeps at the first read of a SuperLU's .L or .U
    (superlu_host_bytes entries)."""
    n_unknowns = max(int(n_unknowns), 1)
    value_bytes = COMPLEX128_BYTES if complex_values else FLOAT64_BYTES
    return int((2.0 * max(float(triangle_entries), float(n_unknowns)) - n_unknowns) * (value_bytes + INT32_BYTES))


def host_lu_bytes(n_unknowns, dimensions=2, components=1, complex_values=True, periodic=False) -> int:
    """superlu_host_bytes of an operator of +-1 cell coupling on a square / cube of n_unknowns / components cells, the
    shape that fills most: counted nested dissection (factor_count.grid_factor_entries), which minimum degree stays
    below on 2D grids (0.5 .. 1.0 of it: 5- and 9-point, 1e3 .. 5e5 cells); in 3D the solver orders by it. periodic:
    one axis closes on itself."""
    from .factor_count import grid_factor_entries   # imports numpy
    dimensions = 3 if dimensions == 3 else 2
    cells = max(float(n_unknowns) / components, 1.0)
    triangle = components ** 2 * grid_factor_entries(cells, dimensions, ordered_leaves=True, periodic=periodic)
    return superlu_host_bytes(triangle, n_unknowns, (2 * dimensions + 1) * components * n_unknowns, complex_values)


def host_counted_lu_bytes(triangle_entries, n_unknowns) -> int:
    """Host bytes of a complex128 SuperLU factor (L + U) from counted entries of one factor triangle (diagonal
    included, e.g. fem.dissection pairs x dofs per site^2): both triangles, the diagonal once."""
    n_unknowns = int(n_unknowns)
    return int(max(2.0 * float(triangle_entries) - n_unknowns, n_unknowns) * COMPLEX128_CSR_ENTRY_BYTES)


def host_real_lu_bytes(n_unknowns, dimensions=2, components=1, periodic=False) -> int:
    """host_lu_bytes of a float64 operator."""
    return host_lu_bytes(n_unknowns, dimensions, components, complex_values=False, periodic=periodic)


# Window arrays (solve dtype) of the flux post-processing after a solve (DiffusionSystem.flux_at_centres): face flows
# and centre averages with their temporaries; + the cross-flux quads (c_xy); dissipation_density keeps its two
# face share arrays once called (lazy) and takes about as many temporaries as the fluxes
_FLUX_ARRAYS = {2: 6, 3: 9}
_CROSS_FLUX_ARRAYS = 6
_DISSIPATION_SHARE_ARRAYS = 2
# window locals alive while linear_solver.factorize runs in a re-assembly or an in-place refresh: every value array
# is deleted (or handed to the system) before it (DiffusionSystem.assemble, _assemble_fused, _refresh_diagonal_terms);
# two masks stay (`fixed` and the new anchor code of a deferred gpu anchor check until the next solve; `fixed` and the
# loss anchors of a refresh). A first assembly holds none
_FACTORIZE_ALIVE_VALUE_ARRAYS = 0
_FACTORIZE_ALIVE_MASKS = 2
# window arrays (solve dtype) of DiffusionSystem.refresh_capacity at its largest (the rhs offset): the new C/dt beside
# the old one, the new solve diagonal, the off-diagonal product A_eff u_fix, the boundary rhs and the offset pair (its
# difference and the new offset beside the old one)
_REFRESH_ARRAYS = 6


def _anchor_check_bytes(ndim) -> int:
    """Bytes per window cell of an anchor labelling (DiffusionSystem._label_anchors) on top of the assembly: the bool
    link image and its int32 labels at 2x resolution (2^ndim pixels per cell), the conducting and anchor masks, the
    int32 scan and gathered labels of labels[anchors] (every cell an anchor with C/dt or an azimuthal order)."""
    return 2 ** ndim * (BOOL_BYTES + INT32_BYTES) + 2 * BOOL_BYTES + 2 * INT32_BYTES


def _assembly_stage_bytes(held, value_bytes, ndim, entries_per_row, n_slots, azimuthal=False, maps_kept=False,
                          first=True, host_twins=False) -> dict:
    """{stage: bytes per window cell} a build_laplacian assembly of DiffusionSystem.assemble holds at each stage, in
    the order the code allocates (arrays are counted from their allocation to their del; the solver holds nothing yet:
    the caller adds what it keeps through a re-assembly). held: what is alive when build_laplacian starts (prepare
    buffers, the caller's C/dt and arrays, the owned coefficient copies, c_xy quads). first: the pattern is built here
    and holds one per-entry map through the gather (LaplacianPattern.take_entry_rows / keep_assembly_maps come after
    it), else both kept maps; maps_kept: the system keeps both maps (re-assemblies through build_laplacian), else
    only entry_rows until the elimination; host_twins: the numpy twin of the elimination gathers free[row] /
    free[column] (one entry-sized temporary at a time; the cupy kernel reads them raw)."""
    index = (2 + entries_per_row) * INT32_BYTES   # indptr, diagonal positions, indices: the kept pattern
    one_map = entries_per_row * INT32_BYTES       # slot_positions or entry_rows
    stages = {}
    if first:   # LaplacianPattern: indptr and diagonal positions, then the largest of
        stages['pattern build'] = held + 2 * INT32_BYTES + max(
            # the slot mask, the int32 scan of the device flatnonzero and its int64 positions
            n_slots * (BOOL_BYTES + INT32_BYTES) + entries_per_row * INT64_BYTES,
            # the slot mask, the int64 positions and their int32 copy (slot_positions)
            n_slots * BOOL_BYTES + entries_per_row * (INT64_BYTES + INT32_BYTES),
            # slot_positions, slot % n_slots (then the rows) and the gathered column offsets (the indices)
            3 * one_map)
    # the pattern and its map(s), the face conductances, the dense slot array, the boundary rhs and the gathered
    # A_eff values (the conductance temporaries before the slots: at most 11 arrays with held edges, below these)
    gather_maps = one_map if first else 2 * one_map
    stages['entry gather'] = held + index + gather_maps + (ndim + n_slots + 1 + entries_per_row) * value_bytes
    # from the gather to the solver setup: conductances, the one CSR value array (A_eff, eliminated in place into
    # A_solve), boundary rhs (the rhs drive in place), conduction diagonal, fixed values, azimuthal diagonal; fixed
    # mask, loss anchors, anchor code (the diagonal sums and the pinned-cell test before them: 2 arrays, below the
    # anchor check)
    maps = (2 if maps_kept else 1) * one_map
    checked = (held + index + maps + (ndim + entries_per_row + 3 + int(bool(azimuthal))) * value_bytes
               + 3 * BOOL_BYTES)
    stages['anchor check'] = checked + _anchor_check_bytes(ndim)
    # the free mask and A_eff u_fix (a CSR product: + its canonical-format test, one bool per row), in-place elimination
    stages['elimination'] = (checked + 2 * value_bytes + BOOL_BYTES
                             + (entries_per_row * value_bytes if host_twins else 0))
    # entry_rows released unless both maps are kept; free mask, then 3 more arrays at a time: A_eff u_fix with the
    # two temporaries of the fixed-diagonal update or with the rhs-offset pair, the offset with the Jacobi pair
    stages['rhs offset'] = checked - (0 if maps_kept else one_map) + 4 * value_bytes
    return stages


def diffusion_full_operator_bytes(window_cells, entries_per_row, n_slots, value_bytes) -> int:
    """Transient device bytes of DiffusionSystem.full_operator (thermal noise, parity checks): the dense slot array,
    the rebuilt CSR values, a released pattern's slot_positions rebuild (bool slot mask, int64 flatnonzero, int32 copy)
    and the diagonal with its loss / capacity sum."""
    return int(window_cells) * (int(n_slots) * (int(value_bytes) + BOOL_BYTES)
                                + int(entries_per_row) * (int(value_bytes) + FLOAT64_BYTES + INT32_BYTES)
                                + 2 * int(value_bytes))


def diffusion_system_estimate(window_cells, precision, cross_term=False, transient=False,
                              dimensions=2, mixed=False, multigrid=False, direct=False,
                              azimuthal=False, wrap=False, flux=False, dissipation=False,
                              backend=None, conformal=False, pcg=True, refactorizes=False, polar=False,
                              caller_arrays=0, role='linear', factor_entries=None) -> MemoryEstimate:
    """DiffusionSystem (core.fv_diffusion) on window_cells (3D: all window voxels, dimensions=3): prepare buffers, CSR
    pattern, the one kept operator (A_solve: no A_eff CSR is kept) and assembly vectors (steady; azimuthal: the kept
    azimuthal diagonal of an (r, z) order m != 0; ONE assembly: a re-assembly drops its predecessor first,
    DiffusionSystem._release_assembly); pcg (the resolved 'linear' solver is pcg, fem.diffusion.pcg_linear_solver;
    False: a direct / banded solver, no CG workspace and no kept Jacobi diagonal); polar (a 2D polar / spherical
    window): its kept r_c d_angle length array; build extra: what the largest stage of the first assembly
    (_assembly_stage_bytes: the solver holds nothing yet, so the stages are compared with the kept total, not added to
    it) or (multigrid) the setup holds above the kept arrays; caller_arrays: window arrays of the solve dtype the
    caller holds through every assemble call beside the system's own copies (magnetic c = nu / r), so also through
    the solver setup; conformal (solver_defaults.conformal_boundaries reaching a 2D system: cut cells) keeps the
    assembly maps; mixed
    (a 'mixed' pcg, precision 'float64'): its float32 operator copy and refinement vectors; multigrid (the pcg
    multigrid preconditioner): its hierarchy, setup products and the host aggregation (not on backend 'gpu', which
    aggregates on the device inside the setup's transients; None: booked); direct (a host SuperLU
    sparse_direct linear solver, the 2D cpu Automatic: True or 'scipy_splu'): the host factor and its float64 CSC input
    copy; a host direct back end name (MUMPS / PARDISO, solvers.host_direct.HOST_DIRECT_BACK_ENDS): its factor
    from factor_entries, the entries of one factor triangle the caller counts on its window's shape
    (definition_helpers.window_factor_entries; None: a square / cube of window_cells), and the arrays the factor object
    keeps beside it
    (solver_host_bytes) instead (a cuDSS one: the caller adds fem.diffusion.cudss_diffusion_estimate). wrap (phi wrap
    of a polar window or a cylindrical sector, symmetry 2.21): 2 more slots in the dense build array; its CSR entries stay within
    the 5 / 7 per row. flux (a caller computing flux_at_centres after its solves): its temporaries, transient phase
    'flux post-processing'; dissipation (2D dissipation_density): the share arrays it keeps (run items); refactorizes
    (the run re-assembles: k / C/dt follow a state or t): a re-assembly's temporaries (phase 're-assembly') and
    (multigrid) the solver re-setup (phase 'refactorisation') beside the run items; transient: the in-place C/dt
    refresh of a step of another length (phase 'capacity refresh'; its multigrid re-setup stays within the build's
    setup peak). The CG, multigrid and direct-factor items are tagged as the solver job `role`'s (solver_item)."""
    value_bytes = FLOAT64_BYTES if precision == 'float64' else FLOAT32_BYTES
    ndim = 3 if dimensions == 3 else 2
    cross = bool(cross_term) and ndim == 2   # 3D: the 7-point operator (core.fv_diffusion_3d), no cross term
    azimuthal = bool(azimuthal) and ndim == 2
    cut_cells = bool(conformal) and ndim == 2
    transient = bool(transient)
    entries_per_row = 7 if ndim == 3 else 9 if cross else 5
    n_slots = entries_per_row + (2 if wrap else 0)   # fv_diffusion_3d._SlotLayout (+ 2 phi-wrap slots)
    cells = int(window_cells)
    # sizes per window cell until the items. prepare: cell area / volume, rhs, unknown (the CG iterates on it: no
    # solution vector), extra_diag / _rhs, fixed values, rhs_full buffer + fixed mask (face-area divisors are separable
    # 1D factors; a 2D polar window: + the r_c d_angle lengths of FaceGeometry)
    prepared = 7 * value_bytes + BOOL_BYTES + (value_bytes if polar and ndim == 2 else 0)
    # + pcg: the PCGSolver residual / direction / CSR product (solvers.pcg.workspace_bytes) + the cached uint8 anchor
    # code
    workspace = (3 if pcg else 0) * value_bytes
    buffers = prepared + workspace + 1
    # free, rhs_offset, fixed_values, rhs_drive, the conduction diagonal, per axis a face conductance array and the
    # assembled coefficient copy (+ pcg: inverse diagonal, + C/dt and the step's source rhs_source, + azimuthal
    # diagonal); the loss-anchor mask (bool); the kept c_xy quad coefficients and their bool mask
    assembly = ((5 + 2 * ndim + int(bool(pcg)) + 2 * int(transient) + int(azimuthal) + int(cross)) * value_bytes
                + (1 + int(cross)) * BOOL_BYTES)
    # A_solve data (the pattern's indices shared); A_eff is never kept (DiffusionSystem.full_operator rebuilds it)
    operators = entries_per_row * value_bytes
    # indptr + diagonal positions per row, indices per entry (int32); the two per-entry assembly maps (slot_positions,
    # entry_rows: int32) stay only where re-assemblies run build_laplacian (c_xy, phi wrap, 2D cut cells:
    # DiffusionSystem._fused_pattern), else one at a time lives through the first assembly (its stages below)
    maps_kept = cross or bool(wrap) or cut_cells
    pattern = (2 + entries_per_row) * INT32_BYTES + (2 * entries_per_row * INT32_BYTES if maps_kept else 0)
    kept_system = buffers - workspace + assembly + operators + pattern   # an assembly's kept arrays, no solver vectors
    # held through a whole assemble call and its solver setup without being kept: the caller's arrays; cut cells with
    # C/dt: the caller's C/dt beside its copy rescaled by the located volume fractions
    through_assemble = int(caller_arrays) * value_bytes + (value_bytes if cut_cells and transient else 0)
    # alive when build_laplacian starts: + the caller's C/dt, the owned coefficient copies, the c_xy quads (coefficient
    # and mask), the cut cells' conducting mask
    held = (prepared + (int(transient) + ndim + int(cross)) * value_bytes + int(cross) * BOOL_BYTES
            + through_assemble + (BOOL_BYTES if cut_cells else 0))
    host_twins = backend != 'gpu'   # None: booked
    first_assembly = _assembly_stage_bytes(held, value_bytes, ndim, entries_per_row, n_slots, azimuthal, maps_kept,
                                           first=True, host_twins=host_twins)
    reassembly = 0
    if refactorizes:   # a run re-assembly on the kept pattern, as bytes above the kept arrays (the solver keeps its
        # vectors and hierarchy through it; its CSR product, mixed copy and Jacobi binding are released first)
        if maps_kept:   # through build_laplacian (c_xy, wrap, cut cells): its stages, the previous coefficient copies
            # and C/dt beside the new ones until the anchor check (DiffusionSystem._release_compared_terms)
            previous = (ndim + int(transient)) * value_bytes
            stages = _assembly_stage_bytes(held, value_bytes, ndim, entries_per_row, n_slots, azimuthal, maps_kept,
                                           first=False, host_twins=host_twins)
            reassembly = max(stages['entry gather'] + previous, stages['anchor check'] + previous,
                             stages['elimination'], stages['rhs offset']) - kept_system
        else:   # fused kernels: the new coefficient copies beside the old ones, A_eff values and the Jacobi output
            # (an upper bound: these do not all overlap); or the anchor labelling of a moved c > 0 pattern, read at the
            # next solve beside the kept arrays
            reassembly = max((entries_per_row + ndim + 1) * value_bytes,
                             _anchor_check_bytes(ndim) + _FACTORIZE_ALIVE_MASKS * BOOL_BYTES) + through_assemble
        if multigrid:   # the previous A_solve values: the kept hierarchy's fine level holds them until the re-setup
            reassembly += entries_per_row * value_bytes
        reassembly *= cells
    items = [('solver buffers', buffers * cells), ('sparse pattern (int32)', pattern * cells),
             ('assembled operator (A_solve)', operators * cells), ('assembly vectors', assembly * cells)]
    if mixed:
        from ..solvers.pcg import mixed_extra_bytes   # numpy only (the fv_diffusion exception of the core rule)
        items.append((solver_item(role, 'mixed-precision CG (float32 operator copy, refinement vectors)'),
                      mixed_extra_bytes(cells, entries_per_row * cells)))
    host_items = []
    setup = 0
    if multigrid:
        from ..solvers import multigrid as amg   # numpy only (the fv_diffusion exception of the core rule)
        items.append((solver_item(role, 'multigrid hierarchy (operators, prolongations, vectors)'),
                      amg.hierarchy_bytes(cells, value_bytes, entries_per_row)))
        # one setup above every kept array. The first one runs before the CG residual and direction exist (2 vectors
        # less), but a later one without a booked phase (the factorize of an in-place refresh, a lagged setup inside a
        # solve) holds them and the two masks, and only the build peak covers it: booked on the full kept total
        alive = (_FACTORIZE_ALIVE_VALUE_ARRAYS * value_bytes + _FACTORIZE_ALIVE_MASKS * BOOL_BYTES) * cells
        setup = alive + amg.setup_extra_bytes(cells, value_bytes, entries_per_row) + through_assemble * cells
        if not (backend == 'gpu' and amg.DEVICE_AGGREGATION):   # the device twin holds no host copy of the CSR
            host_items.append(('multigrid aggregation (transient)', amg.aggregation_host_bytes(cells, entries_per_row)))
        # aggregates and tentative prolongators between setups: numpy arrays (on the cpu backend beside its hierarchy)
        kept_host = 'multigrid aggregates and tentative prolongators (host, kept)'
        if backend == 'cpu':
            items.append((solver_item(role, kept_host), amg.kept_host_bytes(cells)))
        else:   # tagged with the other host items below
            host_items.append((kept_host, amg.kept_host_bytes(cells)))
    if direct:   # solvers.diffusion_direct.DiffusionDirectSolver: one factor per assembly, the previous one dropped
        from ..solvers import host_direct   # numpy only (a function-level exception of the core rule)
        direct = host_direct.sized_direct(direct, cells, dimensions)
        if direct in host_direct.HOST_DIRECT_BACK_ENDS:   # real SPD: PARDISO Cholesky / MUMPS LDL^T
            mixed_factor = host_direct.host_direct_precision(direct) == 'mixed'
            host_items.append((f"host {host_direct.factor_label(direct)} factor "
                               f"({'float32' if mixed_factor else 'float64'}, counted nested dissection)",
                               host_direct.factor_host_bytes(cells, dimensions, complex_values=False, symmetric=True,
                                                             mixed=mixed_factor, library=direct,
                                                             counted_triangle_entries=factor_entries)))
            host_items.append((f'host {host_direct.factor_label(direct)} solver arrays (equilibrated operator, its '
                               'library copy, row scale; mixed: refinement vectors)',
                               host_direct.solver_host_bytes(cells, entries_per_row * cells, complex_values=False,
                                                             mixed=mixed_factor, symmetric=True, library=direct)))
        else:
            from .factor_count import grid_factor_entries
            triangle = grid_factor_entries(cells, dimensions, ordered_leaves=True, periodic=bool(wrap))
            if factor_entries is not None and not wrap:   # counted on the window's shape
                triangle = min(triangle, factor_entries)
            host_items.append(('host SuperLU factor L + U (float64)',
                               superlu_host_bytes(triangle, cells, entries_per_row * cells, complex_values=False)))
    # build peak, as bytes above the kept total (the items): the first assembly's largest stage, reached before the
    # solver allocates anything (so compared with that total, which holds the CG workspace, mixed copies and hierarchy,
    # never added to it); a pcg / mixed / direct setup allocates only kept arrays and ends at the total, with the
    # caller's arrays still held; a multigrid setup runs above it
    kept_total = sum(size for _, size in items)
    build_extra = max(max(first_assembly.values()) * cells - kept_total, through_assemble * cells, setup)
    host_items = solver_items(role, host_items)   # multigrid aggregation, direct factor: all the linear solver's
    run_items, transient_items = [], []
    if reassembly:
        transient_items.append((REASSEMBLY_PHASE, 'DiffusionSystem re-assembly temporaries (run)', reassembly))
        if multigrid:   # every re-assembly's factorize (fresh or lagged setup): the build's setup peak, in the run
            transient_items.append(('refactorisation', solver_item(role, 'multigrid re-setup (run)'), setup))
    if transient:   # DiffusionSystem.refresh_capacity re-eliminates the kept assembly; mixed: the new float32 operator
        # copy, both CSR products and the float32 Jacobi diagonal beside the bound ones while pcg factorizes
        refresh = _REFRESH_ARRAYS * value_bytes
        if mixed:
            refresh = max(refresh, value_bytes + (entries_per_row + 2) * FLOAT32_BYTES)
        transient_items.append((CAPACITY_REFRESH_PHASE, 'C/dt refresh temporaries (a step of another length)',
                                refresh * cells))
    if flux:   # freed when the caller's post-processing returns
        n_flux = _FLUX_ARRAYS[ndim] + (_CROSS_FLUX_ARRAYS if cross else 0)
        transient_items.append(('flux post-processing', f'flux post-processing temporaries ({n_flux} window arrays)',
                                n_flux * value_bytes * cells))
    if dissipation and dimensions != 3:
        run_items.append(('dissipation face shares (kept once computed)',
                          _DISSIPATION_SHARE_ARRAYS * value_bytes * cells))
    return MemoryEstimate.from_items(items, build_extra=build_extra, host_items=host_items, run_items=run_items,
                                     transient_items=transient_items)
