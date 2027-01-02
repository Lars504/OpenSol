"""A built model on the GPU (worker thread only): field sampling, feature results and derived-value evaluation, each
on the mesh of the physics concerned (S7.2); close() releases its GPU data."""
import copy
import math
from contextlib import contextmanager
from dataclasses import dataclass, field as dataclass_field

import numpy as np

from ..core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..core.gpu_memory import pool_used_bytes
from ..core.model_check import model_check_of
from ..core.solver_base import ResultNotApplicable, ResultNotSolved, drop_attributes
from .analytic import SEGMENT_SAMPLINGS, derived_curve_result, derived_names, is_curve_source, result_value, split_key
from .definition_helpers import holds_azimuthal_order, ring_angle_conflict, run_export
from .exceeded_level import FEW_CELLS, AllowedPart, few_cells_text
from .expressions import SWEEP_SOURCE, ExpressionError, compile_expression, evaluate_scalar
from .field_access import DISPLAY_MAX_PIXELS, cut_plane, sharp_corner_text
from .field_access_tensor import LineAccess, MappedAccess, TensorAccess
from .field_access_tetrahedra import TetrahedraAccess
from .field_access_triangles import TriangleAccess
from .field_data import (PLANE_AXES, FieldData, LineProfile, VolumeData,  # noqa: F401 (re-exported)
                         analysis_data, blank_field, display_data)  # noqa: F401 (re-exported)
from .geometry import domain_map
from .mode_scale import mode_scale
from .reference_parameters import model_parameters
from .result_views import plain_scalars
from .schema import FIELD_DERIVED_OPERATIONS, GLOBAL_DERIVED_OPERATION, output_field_names, scalar_output_names
from .solver_hooks import ScalarFeature
from .switches import with_switches

VOLUME_MAX_BYTES = 2 ** 30   # Session.volume default size guard of the host float32 values
CANVAS_NATIVE_CELLS = 4_000_000   # canvas_field(): graded Cartesian planes up to this many cells come native
ELEMENT_ACCESS = {TRIANGLE_MESH: TriangleAccess, TETRAHEDRON_MESH: TetrahedraAccess}   # grid kind -> FieldAccess class


@dataclass
class Snapshot:
    time: float
    fields: dict                # 'physics.component' -> FieldData (3D: the mid-height z cut)
    label: str | None = None    # e.g. 'lambda = 1550 nm' (frequency_domain); None for time snapshots
    cuts: list = dataclass_field(default_factory=list)   # 3D StudySpec.stored_cuts: {'physics.component': FieldData}
                                                          # per stored cut, in stored_cuts order
    segments: dict = dataclass_field(default_factory=dict)   # 3D: {line curve name: LineProfile} at this state of every
                                                              # 3D-segment line curve, on tetrahedra of every line
    live: bool = False          # holds the state the session keeps after the study when that is not the last
                                # snapshot (eigenfrequency resonance 1, mode_analysis mode_index)
    # physics -> LIVE_SOLUTION | StoredSolution | SelectedSolution: the solution every output field of that physics is
    # rendered from (Session.snapshot_field: any field, any cut); live sessions only (RunControl.keep_solutions, the
    # GUI), dropped by Session.close, kept sweep snapshots and parity-sector merges; never saved
    solutions: dict = dataclass_field(default_factory=dict)


class _LiveSolution:
    """Snapshot.solutions entry: the physics still holds this snapshot's state (the study's final state, or a physics
    left unchanged after its solve, e.g. a background physics), so it is read as it is."""

    def __repr__(self):
        return 'LIVE_SOLUTION'


LIVE_SOLUTION = _LiveSolution()


@dataclass(frozen=True, eq=False)
class StoredSolution:
    """Snapshot.solutions entry: host copy of a solver_hooks.SolutionStateSolver's solution_state(materials)."""
    state: dict
    materials: bool             # the state holds the material arrays the renderer reads (couplings change them)
    nbytes: int

    def restore(self, solver):
        solver.restore_solution(self.state)


@dataclass(frozen=True, eq=False)
class SelectedSolution:
    """Snapshot.solutions entry: a solution the solver keeps itself (mode, resonance, harmonic frequency, channel),
    shown again by select(solver, key)."""
    select: object              # callable(solver, key)
    key: object

    def restore(self, solver):
        self.select(solver, self.key)


def solution_bytes(state, seen=None) -> int:
    """Host bytes of the numpy arrays inside a solution_state (dicts / lists / tuples followed), each array counted
    once (a state may hold one array under several keys)."""
    seen = set() if seen is None else seen
    if isinstance(state, np.ndarray):
        if id(state) in seen:
            return 0
        seen.add(id(state))
        return int(state.nbytes)
    if isinstance(state, dict):
        return sum(solution_bytes(value, seen) for value in state.values())
    if isinstance(state, (list, tuple)):
        return sum(solution_bytes(value, seen) for value in state)
    return 0


def snapshot_solution_names(snapshots) -> list:
    """Summary snapshot_solutions: per snapshot the sorted physics names whose fields render from a kept solution."""
    return [sorted(snapshot.solutions) for snapshot in snapshots]


def stored_snapshot_field(snapshot, key, plane=None):
    """The stored FieldData of 'physics.component' key in a snapshot: plane None = the default cut, a 3D plane = a held
    cut at that position (cell-centre positions compared to 1e-9 relative); None when not stored."""
    if plane is None:
        return snapshot.fields.get(key)
    axis, position = plane[0], float(plane[1])
    for fields in [snapshot.fields, *snapshot.cuts]:
        field_data = fields.get(key)
        if (field_data is not None and field_data.plane is not None and field_data.plane[0] == axis
                and math.isclose(float(field_data.plane[1]), position, rel_tol=1e-9, abs_tol=1e-15)):
            return field_data
    return None


def nearest_snapshot_cut(snapshot, key, plane=None):
    """FieldData of 'physics.component' key in a snapshot: the default cut (plane None), else (3D) the cut it holds on
    plane's axis nearest plane's position (the mid-height z cut or a stored cut, so each sweep value's own positions);
    KeyError when none. Host snapshots too (the GUI's kept sweep values)."""
    if plane is None:
        return snapshot.fields[key]
    held = [fields[key] for fields in [snapshot.fields, *snapshot.cuts]
            if key in fields and fields[key].plane is not None and fields[key].plane[0] == plane[0]]
    if not held:
        raise KeyError(f'{key} on a {plane[0]} cut (not among the stored cut planes)')
    return min(held, key=lambda field_data: abs(float(field_data.plane[1]) - plane[1]))


def read_snapshot_field(session, index, key, plane=None):
    """Worker read of snapshot `index` of a session for the GUI: Session.snapshot_field (the stored field, else
    rendered at exactly `plane` from the snapshot's kept solution) when it has either, else nearest_snapshot_cut."""
    physics, component = split_key(key, 'physics.component')
    snapshot = session.snapshots[index]
    if physics in snapshot.solutions or stored_snapshot_field(snapshot, key, plane) is not None:
        return session.snapshot_field(index, component, physics, plane)
    return nearest_snapshot_cut(snapshot, key, plane)


PICTURE_READ = ('read from the stored picture of the field, not from the solution itself: this run holds no profile of '
                'the line (it was made before such lines were stored, or with another line); compute again')


def stored_line_profile(snapshot, name, key, start, end, height=None, side=('', ''), drawn_half=False):
    """The LineProfile a snapshot stored of line curve `name` (Snapshot.segments), None without one: also when it was
    stored of another field than 'physics.component' key, another line (start, end [m], two or three coordinates;
    height: the z of a line of two, None = not compared) or another side (the curve's interface and projection), and
    where a line of two reaches the half that the snapshot's field was unfolded into (the profile covers the drawn half
    only, the cut both), unless the drawn_half is what is asked for."""
    profile = snapshot.segments.get(name)
    if (profile is None or key != f'{profile.physics}.{profile.component}'
            or tuple(side) != (profile.interface, profile.projection)):
        return None
    wanted, stored = (*start, *end), (*profile.start[:len(start)], *profile.end[:len(end)])
    if height is not None and len(start) == 2:
        wanted, stored = (*wanted, height), (*stored, profile.start[2])
    if not np.allclose(wanted, stored, rtol=1e-12, atol=0.0):
        return None
    unfolded = len(start) == 2 and not drawn_half and getattr(snapshot.fields.get(key), 'unfolded', False)
    if unfolded and np.isnan(profile.centres[0]).any():
        return None
    return profile


def read_snapshot_line(session, index, name, key, start, end, plane=None, sampling='nearest', side=('', ''), spec=None):
    """Worker read of a line curve in snapshot `index` of a session for the GUI: the stored profile of this line
    (stored_line_profile; side: its interface and projection), else read from the snapshot's kept solution; None when
    it has neither or the field holds the line's cells (a line of two coordinates on a tensor mesh)."""
    physics, component = split_key(key, 'physics.component')
    snapshot, segment = session.snapshots[index], len(start) == 3
    height = None if segment or session.domain.dimensions != 3 else cut_plane(plane, session.domain.size_z)[1]
    profile = stored_line_profile(snapshot, name, key, start, end, height, side)
    if profile is not None or physics not in snapshot.solutions:
        return profile
    with session.restored_snapshot(index, [physics]):
        if segment:
            return session.segment_profile(component, start, end, physics=physics, sampling=sampling)
        return session.cut_line_profile(component, start, end, physics=physics, plane=plane, side=side, spec=spec)


def live_snapshot_index(snapshots):
    """Index of the last snapshot flagged live (summary live_snapshot), None = the last snapshot is the live state."""
    return next((index for index in range(len(snapshots) - 1, -1, -1) if snapshots[index].live), None)


@dataclass
class BuildSummary:
    """CPU-only description of a built session (sent to the GUI)."""
    title: str
    nx: int
    ny: int
    n_cells: int
    dt: float | None            # runner sync step; None when nothing steps in time
    dx_min: float
    dx_max: float
    npml_sides: dict
    physics: list               # [(name, physics type label)]
    fields: list                # [(physics, FieldInfo)]
    feature_results: list       # [(physics, feature, result_kind)]
    gpu_bytes: int              # cupy pool used bytes of the whole process (other live sessions included)
    build_seconds: float
    warnings: list
    session_gpu_bytes: int | None = None   # pool used minus Session.pool_baseline_bytes; None without a baseline
    gpu_breakdown: list = dataclass_field(default_factory=list)   # [(build stage, pool used-bytes change)] (ledger)
    stage_seconds: list = dataclass_field(default_factory=list)   # [(build stage, wall s)] (ledger, + validation)
    gpu_peak_bytes: int | None = None      # build high-water mark of the pool (MemoryLedger.peak_bytes)
    gpu_budget: int | None = None          # pool limit during the build, None when none was set
    gpu_estimate: dict | None = None       # builder memory-estimate record (gpu_steady, gpu_build_peak, host, items,
                                           # host_range_bytes, steady_deviation, peak_deviation); None:
                                           # no estimate was made
    nz: int = 1                            # 3D models: z cells (PML included); n_cells = nx * ny * nz
    z_centers: tuple = ()                  # 3D models: window cell-centre heights [m] (results cut-plane selector)
    x_centers: tuple = ()                  # 3D models: window cell centres along x / y [m] (side cut planes)
    y_centers: tuple = ()
    meshes: list = dataclass_field(default_factory=list)   # Session.mesh_records(): one record per built mesh; the
                                                            # nx / ny / dx fields above describe the first mesh


class ScalarNotReported(ValueError):
    """A declared scalar output that its solver does not report in this state: before the first step, or never in this
    study (a name that no physics declares is an ExpressionError)."""


class Session:
    """Solvers, runner and renderers of a built ModelSpec plus stored snapshots; use from the worker thread only.
    close() releases the GPU data; snapshots, spec, registry and parameters stay readable. Several meshes (S7.2):
    fields, feature results and 3D reads of a physics act on its own mesh (a mesh view: a shallow copy whose domain /
    context are that mesh's), derived values on the mesh of the first physics their expression names (D3), the other
    fields interpolated onto it. A physics on a triangle mesh exposes renderer.fem_field(component) -> (Lagrange
    DofMap, coefficients) instead of device_field (rasterised fields, quadrature-sample derived values)."""

    def __init__(self, spec, registry, parameters, domain, sim, context, features, build_seconds, warnings=()):
        self.spec = spec
        self.registry = registry
        self.parameters = parameters
        self.domain = domain                # the first mesh's (sim.domain); a mesh view: its own mesh's
        self.domains = {mesh_domain.mesh_name: mesh_domain for mesh_domain in sim.domains}   # mesh name -> domain
        self.sim = sim
        self.runner = sim.runner
        self.physics = dict(sim.physics)
        self.context = context
        self.features = features            # (physics, feature) -> runtime object (None when apply returned None)
        self.snapshots = []
        self.keep_solutions = False         # snapshots keep Snapshot.solutions (study._run_built: RunControl's flag)
        self.live_selections = {}           # physics -> SelectedSolution it shows now (studies note each select)
        self.shown_modes = {}               # physics -> mode_scale.ModeScale of the solved mode it shows
        self._cut_samples = spec.study.cut_samples   # the cut_samples property
        self.build_seconds = float(build_seconds)
        self.warnings = list(warnings)
        self.warning_log = None             # study._WarningLog of the run_study that built it (None: built alone)
        self.followed_modes = {}            # physics -> resonance a frequency window follows (resonance_window) or a
        #                                     sweep of eigenfrequency studies (resonance_follow)
        self.followed_resonance = None      # the record of resonance_follow in this run (None: nothing followed)
        self.sweep_point = None             # (index, value) of the parameter sweep this run belongs to
        self.kept_checks = None             # validate.KeptBuildChecks of a reused sweep build, from its second value on
        self.run_finished = False           # the results are those of a finished run (study._run_built)
        self._renderers = {}
        self._access = None                 # this view's FieldAccess (the `access` property; display caches inside)
        self.domain_map = domain_map(spec, parameters)   # geometry.DomainMap: Cartesian, polar or spherical window
        self._field_names = output_field_names(spec, registry)
        self._scalar_names = scalar_output_names(spec, registry, parameters)   # '<physics>_<scalar>' (E5)
        self.pool_baseline_bytes = None     # pool used bytes before this build (set by study.build_session)
        self.pool_baseline_free_bytes = 0   # free pool bytes then (chunk remainders of open Results' arrays)
        self.external_baseline_bytes = None   # live cuDSS bytes outside the pool before this build (build_session)
        self.phase_memory = {}              # physics -> run phase -> its measured record (study.measured_phase)
        self.build_memory = None            # builder memory record: MemoryLedger.as_record() + 'estimate' (or None)
        self.time_estimate = None           # core.time_estimate.TimeEstimate of one study run (None: no profile)
        self.reruns = 0                     # reset_run_records calls: a rerun's solver counters start at the last run's
        self.closed = False
        self._parent = None                 # a mesh view: the Session it acts for (None: this is the Session)
        self._mesh_views = {}               # mesh name -> mesh view (other meshes than the first)
        self._window_transfers = {}         # (source mesh, target mesh) -> window-to-window interpolating GridTransfer
        # {(mesh, physics, field): window array} while shared_field_reads is active (None: every read renders afresh)
        self._field_reads = None
        self.run_extremes = None   # run_extremes.RunExtremes of the last time-dependent run (over_time values)
        self._time_within_step = None   # at_time
        # {(mesh, renderer id, component): (renderer, plane source)} while shared_plane_reads is active
        self._plane_reads = None

    @property
    def time(self) -> float:
        self._require_open()
        root = self._parent or self
        return float(self.runner.t) if root._time_within_step is None else root._time_within_step

    @contextmanager
    def at_time(self, time):
        """Within the block `time` [s] is the session's (t of the derived values): a state between two ticks."""
        root = self._parent or self
        before, root._time_within_step = root._time_within_step, float(time)
        try:
            yield
        finally:
            root._time_within_step = before

    def close(self):
        """Release the GPU data (solvers, runner, couplings, feature objects, renderers, build caches) without
        relying on gc; idempotent. Afterwards only snapshots, spec, registry and parameters are usable."""
        if self.closed:
            return
        for snapshot in self.snapshots:   # kept solutions need the solvers (and free their host copies)
            snapshot.solutions = {}
        self.live_selections.clear()
        # objects that refer to themselves (a solver through its sources, ports and design regions, a domain through its
        # point store, a context through its masks) or to this session (mesh views, which share its snapshots)
        context, owned = self.context, [*self.physics.values(), *self.domains.values(), *self._mesh_views.values()]
        if context is not None:
            mesh_contexts = [context, *context.other_meshes.values()]
            own_contexts = [own for mesh_context in mesh_contexts for own in mesh_context.own_contexts]
            owned += [own.domain for own in own_contexts]   # of physics with their own permittivity
            mesh_contexts += own_contexts
            owned += mesh_contexts
            for mesh_context in mesh_contexts:
                if mesh_context.domain is not None:
                    mesh_context.release_caches()
                mesh_context.material_regions, mesh_context.own_contexts = [], ()
                mesh_context.sim = mesh_context.domain = None
            owned += [built.runtime for records in context.solver_records.values() for built in records.values()]
            context.release_shared()   # solver runtimes, grid transfers, time updates hold device data
            context.other_meshes = {}
        if self.sim is not None:
            self.sim.clear()
        self.physics.clear()
        self.features.clear()
        self._renderers.clear()
        self._access = None
        self._mesh_views.clear()
        self._window_transfers.clear()
        drop_attributes(owned)
        self.domains = {}
        self.domain = self.sim = self.runner = self.context = None
        self.closed = True

    # ---- reused sweep builds (SweepSpec.reuse_build, model.sweep_reuse) ----
    def set_parameter_values(self, values):
        """Set the parameters {name: value} on this kept build: the spec and parameters change in place (the build
        contexts and mesh views share them), then every parameter follower whose values changed re-sets them."""
        self._require_open()
        root = self._parent or self
        for name, value in values.items():
            root.spec.parameter(name).expression = repr(float(value))
        parameters = with_switches(root.spec, model_parameters(root.spec))
        root.parameters.clear()
        root.parameters.update(parameters)
        for follower in root.context.parameter_followers:
            follower.update(root.parameters)

    def reset_run_records(self):
        """Before a rerun of this kept build: drop the snapshots, set the runner clock to 0 and call every physics'
        reset_records() (solver_hooks.RerunSolver; take the kept snapshots first). Solver work counters stay cumulative:
        the rerun's time_check subtracts its start counters (reruns > 0)."""
        self._require_open()
        root = self._parent or self
        root.reruns += 1
        root.snapshots.clear()   # in place: mesh views share the list
        root.live_selections.clear()
        root.runner.rewind()
        for solver in root.runner.physics.values():
            solver.reset_records()
        if root.runner.switching is not None:
            root.runner.switching.reset()

    # ---- meshes (S7.2) ----
    def domain_of(self, physics):
        """Domain (Domain3D, TriangleDomain) of the mesh a physics runs on."""
        self._require_open()
        self._solver(physics)
        return self.sim.domain_of(physics)

    def mesh_of(self, physics) -> str:
        """Name of the mesh a physics runs on."""
        return self.domain_of(physics).mesh_name

    def window_shape(self, physics=None) -> tuple:
        """Window cells (wx, wy(, wz)) of the physics' mesh (None: the first mesh); a triangle mesh: (window
        elements,); a tetrahedron mesh: its sample lattice (the cells of its 3D reads)."""
        self._require_open()
        return (self if physics is None else self._physics_view(physics)).access.window_shape()

    @property
    def access(self):
        """FieldAccess of this view's mesh (cached): by grid kind, a tensor window also by its DomainMap (1D line,
        polar / spherical, Cartesian)."""
        if self._access is None:
            if self.domain.grid_kind != TENSOR_MESH:
                access_class = ELEMENT_ACCESS[self.domain.grid_kind]
            else:
                access_class = (LineAccess if self.domain_map.line else MappedAccess if self.domain_map.mapped
                                else TensorAccess)
            self._access = access_class(self)
        return self._access

    def mesh_records(self) -> list:
        """[{name, kind, shape (cells incl. padding; null on triangles), elements (triangles, else null), cells,
        window_cells, dx_min, dx_max (physical cell lengths / element edges, m), physics, ledger [[build stage, bytes]
        of this mesh: owners naming it or one of its physics; every line with one mesh]}] in mesh order."""
        self._require_open()
        breakdown = (self.build_memory or {}).get('breakdown', ())
        records = []
        for name in self.domains:
            view = self._mesh_view(name)
            mesh_physics = [physics for physics in self.physics if self.mesh_of(physics) == name]
            prefixes = tuple(prefix for physics in mesh_physics   # the builder's ledger owners of its physics
                             for prefix in (f"physics '{physics}'", f"solver '{physics}.", f"feature '{physics}/"))
            ledger = [[owner, int(size)] for owner, size in breakdown
                      if len(self.domains) == 1 or owner.endswith(f' {name}') or owner.startswith(prefixes)]
            dx_min, dx_max = view.access.size_range()
            records.append({'name': name, **view.access.mesh_record(), 'dx_min': dx_min, 'dx_max': dx_max,
                            'physics': mesh_physics, 'ledger': ledger})
        return records

    def mesh_arrays(self) -> dict:
        """{mesh name: host arrays} for meshes.npz: tensor {kind, x_edges, y_edges(, z_edges)} = the window cell edges
        in Domain coordinates (logical r - radius_min / angle on polar windows), triangles {kind, points, triangles,
        pml_faces}, tetrahedra {kind, points, tets}."""
        self._require_open()
        return {name: self._mesh_view(name).access.mesh_arrays() for name in self.domains}

    def _mesh_view(self, mesh_name):
        """This Session on one of its meshes: itself for the first mesh, else a cached shallow copy whose domain,
        context and display caches are that mesh's (everything else shared)."""
        root = self._parent or self
        if mesh_name == root.domain.mesh_name:
            return root
        view = root._mesh_views.get(mesh_name)
        if view is None:
            if mesh_name not in root.domains:
                raise KeyError(f"no mesh '{mesh_name}' in this session; built: {', '.join(root.domains)}")
            view = copy.copy(root)
            view.domain = root.domains[mesh_name]
            view.context = root.context.context_of_mesh(mesh_name)
            view._access = None
            view._mesh_views = {}
            view._parent = root
            root._mesh_views[mesh_name] = view
        return view

    def _physics_view(self, physics):
        """The mesh view of the mesh physics runs on."""
        return self._mesh_view(self.sim.domain_of(physics).mesh_name)

    def _evaluation_view(self, names):
        """S7.2 D3: the mesh view of the first physics (model order) whose output fields the names read (as validate's
        info); this view when they read none."""
        order = [physics_spec.name for physics_spec in self.spec.physics]
        named = {self._field_names[name][0] for name in names if name in self._field_names}
        named = [physics for physics in order if physics in named]
        return self._physics_view(named[0]) if named else self

    def automatic_results(self) -> list:
        """[(physics, name, result kind)] of the PhysicsType.automatic_results of this model."""
        return [(name, automatic.name, automatic.result_kind) for name in self.physics
                for automatic in self._physics_type(name).automatic_results
                if (name, automatic.name) not in self.features
                and (automatic.listed is None or automatic.listed(self.spec, self.spec.physics_by_name(name)))]

    # ---- description ----
    def summary(self) -> BuildSummary:
        """BuildSummary of the first mesh (a triangle mesh: nx = elements, ny = 1) plus every mesh's record."""
        self._require_open()
        grid = getattr(self.domain, 'grid', None)   # a TriangleDomain has none
        dx_min, dx_max = self.access.size_range()
        shape = self.domain.materials.shape
        dt = self.runner.dt_sync
        feature_results = []
        for physics_name, feature_name in self.features:
            result_kind = self._feature_type(physics_name, feature_name).result_kind
            if result_kind is not None:
                feature_results.append((physics_name, feature_name, result_kind))
        feature_results += self.automatic_results()
        used_bytes = pool_used_bytes()
        baseline_bytes = self.pool_baseline_bytes
        memory = self.build_memory or {}
        return BuildSummary(
            title=self.spec.title, nx=shape[0] if grid is None else grid.nx, ny=1 if grid is None else grid.ny,
            n_cells=math.prod(shape), dt=float(dt) if math.isfinite(dt) else None, dx_min=dx_min, dx_max=dx_max,
            npml_sides=dict(getattr(self.domain, 'npml_sides', None) or {}),
            physics=[(name, self._physics_type(name).label) for name in self.physics],
            fields=self.available_fields(), feature_results=feature_results,
            gpu_bytes=used_bytes, build_seconds=self.build_seconds, warnings=list(self.warnings),
            session_gpu_bytes=None if baseline_bytes is None else used_bytes - baseline_bytes,
            gpu_breakdown=[(owner, size) for owner, size in memory.get('breakdown', ())],
            stage_seconds=[(owner, seconds) for owner, seconds in memory.get('seconds', ())],
            gpu_peak_bytes=memory.get('peak_bytes'), gpu_budget=memory.get('budget'),
            gpu_estimate=memory.get('estimate'),
            nz=shape[2] if len(shape) == 3 else 1, z_centers=self.cut_centers('z'), x_centers=self.cut_centers('x'),
            y_centers=self.cut_centers('y'), meshes=self.mesh_records())

    def renderer(self, physics):
        """Cached PhysicsRenderer of a physics."""
        self._require_open()
        renderer = self._renderers.get(physics)
        if renderer is None:
            renderer = self._solver(physics).renderer()
            self._renderers[physics] = renderer
        return renderer

    def show_mode_of(self, physics):
        """A study made `physics` show a solved mode: its fields are read as a shape of a given scale from now on."""
        scale = mode_scale(self.spec.physics_by_name(physics).type)
        if scale is not None:
            self.shown_modes[physics] = scale

    def available_fields(self):
        """[(physics, FieldInfo)] of every renderable component of this study type (FieldInfo.requires_study), physics in
        build order."""
        self._require_open()
        study_type = self.spec.study.type
        return [(name, info) for name in self.physics for info in self.renderer(name).field_infos.values()
                if info.available_in(study_type)]

    # ---- fields ----
    def display_field(self, component, physics=None, max_pixels=DISPLAY_MAX_PIXELS, plane=None,
                      reduction=None) -> FieldData:
        """Field on a uniform display grid over physical_extent(): when the mesh is non-uniform or the window has more
        than max_pixels cells, the cells reduced per pixel on the run backend before the host copy (native_shape and
        FieldData.reduction set; reduction: a viz.display_reduce mode 'peak' | 'mean' | 'nearest', None = the
        field's default_reduction). physics=None -> unique owner; plane as in field(). The physics' own mesh; a
        triangle mesh: a raster of max_pixels over the window (FE values at the pixel centres combined with the
        display nodes inside each pixel by the same mode, + triangulation); a polar / spherical window: the
        containing-cell image with the cells whose drawing-plane centres lie in each pixel reduced into it by the
        same mode (host). Display data only: analysis reads take field() or stored_field()."""
        self._require_open()
        physics = self._owner(component, physics)
        view = self._physics_view(physics)
        if view is not self:
            return view.display_field(component, physics, max_pixels, plane, reduction)
        return self.access.display_field(physics, component, max_pixels, plane, reduction)

    def canvas_field(self, component, physics=None, plane=None, max_cells=CANVAS_NATIVE_CELLS,
                     samples=False) -> FieldData:
        """Field for the GUI canvas: on a graded Cartesian tensor mesh the native window cells with their centres
        (field(); the canvas resamples them to the zoomed range) when the plane has at most max_cells cells, else
        display_field(); samples: stored_field(max_pixels=DISPLAY_MAX_PIXELS) in place of display_field (cell
        samples with their display image, what snapshot_field renders from a kept solution)."""
        self._require_open()
        physics = self._owner(component, physics)
        view = self._physics_view(physics)
        if view is not self:
            return view.canvas_field(component, physics, plane, max_cells, samples)
        return self.access.canvas_field(physics, component, plane, max_cells, samples)

    def stored_field(self, component, physics=None, plane=None, max_pixels=DISPLAY_MAX_PIXELS,
                     cells=False) -> FieldData:
        """The FieldData a snapshot stores: values for analysis reads (profiles, curve errors, exports), with
        FieldData.display = the display_field image of the same state (the default reduction; one plane read) when
        what is shown differs from them. cells: the field() values (window cells; polar / spherical: the
        containing-cell image, triangles: the raster); else cell samples on a uniform grid of at most max_pixels
        pixels: on tensor cells the window cell containing each pixel centre (square pixels of at least the finest
        cell; the same samples as every earlier save), on triangles the raster at max_pixels, polar / spherical the
        containing-cell image at max_pixels, drawn when read from the cells it keeps
        (native_cells); native_shape set and reduction 'nearest' when a pixel spans several
        cells. Never a peak / mean image (analysis_data accepts it)."""
        self._require_open()
        physics = self._owner(component, physics)
        view = self._physics_view(physics)
        if view is not self:
            return view.stored_field(component, physics, plane, max_pixels, cells)
        return self.access.stored_field(physics, component, plane, int(max_pixels), cells)

    def field(self, component, physics=None, plane=None, native=False) -> FieldData:
        """Field on the native window cells, with the centres of those cells (as Results.field). 3D models: plane
        (axis 'x' | 'y' | 'z', position [m]) cuts normal to axis at the window cell containing the position (None =
        mid-height z); 2D models take None only. Polar / spherical windows: the containing-cell image of
        _mapped_field_data at 4 pixels per window cell (within MAPPED_FIELD_PIXELS), or with native the window cells
        themselves (_logical_field_data); native changes nothing on a Cartesian grid. A cylindrical (r, phi, z) sector
        takes z cuts only, each shown as the polar window. 1D models: the (wx, 1) cells along the drawing's x axis
        (_line_field_data), with or without native. The physics' own mesh (FieldData.mesh); a triangle mesh: a raster
        of 4 pixels per element (within TRIANGLE_FIELD_PIXELS) plus the triangulation, which has the node values."""
        self._require_open()
        physics = self._owner(component, physics)
        view = self._physics_view(physics)
        if view is not self:
            return view.field(component, physics, plane, native)
        return self.access.field(physics, component, plane, native)

    @property
    def cut_samples(self) -> int | None:
        """Points along the longest window side of the pictures of cut planes on tetrahedra (StudySpec.cut_samples;
        None: the sample lattice). Pictures only (FieldData.display, canvas_field): field() and stored values keep the
        lattice, lines and derived values read the solution, so no result depends on it. May be set on a live session at
        any time."""
        return (self._parent or self)._cut_samples

    @cut_samples.setter
    def cut_samples(self, samples):
        (self._parent or self)._cut_samples = samples

    def sampled_cut(self, component, physics=None, plane=None, samples=None) -> FieldData:
        """The cut of field(plane=) on a tetrahedron mesh with `samples` points along the longest window side (None:
        cut_samples), at least the sample lattice's; ValueError on other meshes, and where the host memory does not take
        the points."""
        self._require_open()
        physics = self._owner(component, physics)
        samples = self.cut_samples if samples is None else samples
        return self._physics_view(physics).access.sampled_cut(physics, component, plane, samples)

    def with_picture(self, field_data) -> FieldData:
        """field_data of the live state (a cut of field()) with its picture at cut_samples as FieldData.display; itself
        on other meshes and without cut_samples."""
        self._require_open()
        return self._physics_view(field_data.physics).access.with_picture(field_data)

    def snapshot_field(self, index, component, physics=None, plane=None) -> FieldData:
        """FieldData of snapshot `index`: the stored one (stored_snapshot_field; its picture sampled again from the
        kept solution where cut_samples asks for more points than it has), else canvas_field(samples=True)
        rendered from the snapshot's kept solution of the physics (any field, any 3D plane; values for analysis reads,
        FieldData.display for display paths, as stored); KeyError when it has neither."""
        self._require_open()
        physics = self._owner(component, physics)
        snapshot = (self._parent or self).snapshots[index]
        stored = stored_snapshot_field(snapshot, f'{physics}.{component}', plane)
        if stored is not None:
            if physics not in snapshot.solutions or not self._physics_view(physics).access.lacks_picture(stored):
                return stored
            with self.restored_snapshot(index, [physics]):
                return self.with_picture(stored)
        if physics not in snapshot.solutions:
            where = '' if plane is None else f' on the {plane[0]} = {float(plane[1]):.6g} m cut'
            raise KeyError(f'snapshot {index + 1} stores no {physics}.{component}{where} and keeps no solution of '
                           f"'{physics}' to render it from (snapshot solutions: GUI runs, within a quarter of the free "
                           'host memory)')
        with self.restored_snapshot(index, [physics]):
            return self.canvas_field(component, physics, plane=plane, samples=True)

    @contextmanager
    def restored_snapshot(self, index, names):
        """Context: the named physics hold snapshot `index`'s kept solutions (Snapshot.solutions) and the runner clock
        its time; on exit the live state again (a StoredSolution: the solver's own solution_state taken first; a
        SelectedSolution: live_selections). Reads only inside: never step or solve. KeyError for a physics without
        one."""
        self._require_open()
        root = self._parent or self
        snapshot = root.snapshots[index]
        missing = [name for name in names if name not in snapshot.solutions]
        if missing:
            raise KeyError(f"snapshot {index + 1} keeps no solution of {', '.join(missing)}")
        restores = [(name, snapshot.solutions[name]) for name in names if snapshot.solutions[name] is not LIVE_SOLUTION]
        live_time = root.runner.t
        backups = []
        try:
            for name, solution in restores:
                solver = root.physics[name]
                backups.append((solver, root._live_solution(name, solution, solver)))
                solution.restore(solver)
            if restores:
                root.runner.t = snapshot.time
            yield snapshot
        finally:
            for solver, backup in reversed(backups):
                backup.restore(solver)
            root.runner.t = live_time

    def _live_solution(self, name, solution, solver):
        """What restores physics `name` to its live state after `solution` was restored."""
        if isinstance(solution, StoredSolution):
            state = solver.solution_state(materials=solution.materials)
            return StoredSolution(state, solution.materials, solution_bytes(state))
        live = self.live_selections.get(name)
        if live is None:
            raise KeyError(f"physics '{name}': no live selection noted (Session.live_selections), so its live state "
                           'could not be shown again after the snapshot read')
        return live

    def segment_profile(self, component, start, end, physics=None, sampling='nearest') -> LineProfile:
        """Field along the 3D segment start -> end [m] (x, y, z) of a 3D model: sampling 'nearest' = the containing
        window cell of each sample (segment_cells), 'trilinear' = interpolated between the 8 surrounding cell centres
        (centres = the sample points); tetrahedra, whatever the sampling: the solution itself at the sample points; NaN
        outside the window, no mirror unfolding; z planes via device_plane when the renderer has it (no volume
        temporaries); on the physics' own mesh."""
        self._require_open()
        physics = self._owner(component, physics)
        view = self._physics_view(physics)
        if view is not self:
            return view.segment_profile(component, start, end, physics, sampling)
        if self.domain.dimensions != 3:
            raise ValueError('segment_profile needs a 3D model (domain size_z); 2D line profiles sample field()')
        if sampling not in SEGMENT_SAMPLINGS:
            raise ValueError(f'sampling must be one of {SEGMENT_SAMPLINGS}, got {sampling!r}')
        start, end = (tuple(float(value) for value in point) for point in (start, end))
        if len(start) != 3 or len(end) != 3:
            raise ValueError(f'segment start and end must be (x, y, z) in m, got {start!r}, {end!r}')
        if start == end:
            raise ValueError(f'the segment has zero length (start = end = {start!r}): give distinct points')
        return self.access.segment_profile(physics, component, start, end, sampling)

    def cut_line_profile(self, component, start, end, physics=None, plane=None, side=('', ''), spec=None):
        """LineProfile along the line start -> end [m] of a triangle mesh, or on tetrahedra given in the axes of a cut
        plane (axis, position [m]; None = mid-height z), as segment_profile: the solution itself at the points of the
        line. side (triangles): (interface selection, projection) of an AnalyticCurveSpec, the selection of `spec`
        (None: this session's). None on tensor meshes, where field() holds the cells a line reads
        (viz.common.line_profile)."""
        self._require_open()
        physics = self._owner(component, physics)
        return self._physics_view(physics).access.cut_line_profile(physics, component, start, end, plane, *side,
                                                                  spec=spec)

    def volume(self, component, physics=None, max_bytes=VOLUME_MAX_BYTES) -> VolumeData:
        """Host float32 (wx, wy, wz) copy of a 3D field on the window cells with their centres (a cylindrical sector:
        r [m], phi [rad], z [m]), fetched one z plane at a time (device_plane when the renderer has it); ValueError
        above max_bytes of host values; on the physics' own mesh."""
        self._require_open()
        if self.domain.dimensions != 3:
            raise ValueError('volume needs a 3D model (domain size_z); 2D models: field()')
        physics = self._owner(component, physics)
        view = self._physics_view(physics)
        if view is not self:
            return view.volume(component, physics, max_bytes)
        window_shape = self.access.window_shape()
        n_bytes = 4 * math.prod(window_shape)
        if n_bytes > max_bytes:
            raise ValueError(f'the {" x ".join(str(count) for count in window_shape)} window field needs '
                             f'{n_bytes / 2**20:.0f} MiB, above max_bytes {max_bytes / 2**20:.0f} MiB: raise '
                             f'max_bytes, or export cut planes (field(plane=)) instead')
        return self.access.volume(physics, component)

    def cut_centers(self, axis, physics=None) -> tuple:
        """Window cell centres [m] along axis of a 3D model (the cut positions field() can show) on the physics' mesh
        (None: the first mesh); () in 2D and for x / y of a cylindrical sector (z cuts only)."""
        self._require_open()
        if physics is not None and self._physics_view(physics) is not self:
            return self._physics_view(physics).cut_centers(axis)
        if self.domain.dimensions != 3:
            return ()
        return self.access.cut_centers(axis)

    def field_range(self, component, physics=None, plane=None):
        """{min, max, abs_max, abs_max_at [m], where (what was read), cut_outside (the cut of field(plane=) passes
        through none of the field; None: not known)} of a field over the whole part of the mesh that holds it: 3D
        models, and 2D fields that part of a triangle mesh holds; None where the cells of field() are all of it, or no
        value is finite. The drawn part, without mirror images."""
        self._require_open()
        physics = self._owner(component, physics)
        return self._physics_view(physics).access.field_range(physics, component, plane)

    def cut_outside(self, component, physics=None, plane=None):
        """Whether the cut of field(plane=) of a 3D model passes through none of the elements that hold the field; None:
        not known (tensor cells, or a renderer that does not tell)."""
        self._require_open()
        physics = self._owner(component, physics)
        return self._physics_view(physics).access.cut_outside(physics, component, plane)

    def values_at(self, physics, field_name, points) -> np.ndarray:
        """float64 (n,) values of output field `field_name` of a physics at (n, d) model points [m] on its own mesh
        (FieldAccess.values_at of its kind: a Cartesian 2D tensor window clamped bilinear between the window centres,
        triangles FE evaluation, tetrahedra renderer samples, NaN outside the mesh); ValueError where the mesh cannot
        read points or for a result of another shape."""
        self._require_open()
        self._solver(physics)
        points = np.ascontiguousarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] not in (2, 3):
            raise ValueError(f"values_at '{physics}.{field_name}': points must be (n, 2) or (n, 3), got "
                             f'{points.shape}')
        values = self._physics_view(physics).access.values_at(physics, field_name, points, None, {})
        values = np.asarray(values, dtype=np.float64)
        if values.ndim == 0:   # a uniform state value
            values = np.full(len(points), float(values))
        if values.shape != (len(points),):
            raise ValueError(f"values_at '{physics}.{field_name}': {values.shape} values for {len(points)} points")
        return values

    def mode_fields(self, mode=1, physics=None):
        """mode_fields.ModeFields (complex E and H at points with integration weights) of mode number `mode` of an em_modes
        physics (physics: its name, None: the only one), of its last solve; Results.mode_fields."""
        self._require_open()
        names = [name for name, solver in self.physics.items() if hasattr(solver, 'complex_mode_fields')]
        if physics is None and len(names) != 1:
            raise ValueError('mode_fields: ' + (f"name one of the em_modes physics {', '.join(names)} (physics=)"
                                                if names else 'this model has no em_modes physics'))
        name = names[0] if physics is None else physics
        if name not in names:
            raise ValueError(f"mode_fields: physics '{name}' is no em_modes physics of this model"
                             + (f" ({', '.join(names)})" if names else ''))
        return self.physics[name].complex_mode_fields(mode)

    def feature_result(self, physics, feature, **options) -> dict:
        """FeatureType.result of an enabled, built feature, or of a PhysicsType.automatic_results entry (a model feature
        of that name wins; options passed through as a dict); the callback gets the
        mesh view of the physics (session.domain = its mesh's). An 'export_file' is made unique across the run's
        physics here (definition_helpers.run_export: a SPICE .sub's subckt name follows the file), so live, saved and
        loaded results name the written file. Numbers beside the arrays (table rows, extras) are plain, never numpy
        scalars (result_views.plain_scalars): every result passes here. ResultNotApplicable for a result the callback
        does not have because this study does not fill it (FeatureType.result_studies)."""
        self._require_open()
        key = (physics, feature)
        automatic = (self._physics_type(physics).automatic_result(feature)
                     if key not in self.features and physics in self.physics else None)
        if automatic is not None:
            return plain_scalars(automatic.result(self._physics_view(physics), self.physics[physics], None, None,
                                                  dict(options)))
        if key not in self.features:
            built = ', '.join(f'{p}.{f}' for p, f in self.features) or 'none'
            raise KeyError(f"no built feature '{feature}' in physics '{physics}'; built features: {built}")
        feature_type = self._feature_type(physics, feature)
        if feature_type.result is None:
            raise ValueError(f"feature '{physics}.{feature}' ({feature_type.name}) produces no result")
        feature_spec = self.spec.physics_by_name(physics).feature(feature)
        try:
            result = feature_type.result(self._physics_view(physics), self.physics[physics], self.features[key],
                                         feature_spec, dict(options))
        except (ValueError, RuntimeError) as exc:
            if (feature_type.result_applies(self.spec.study, physics)
                    or not (type(exc) in (ValueError, RuntimeError) or isinstance(exc, ResultNotSolved))):
                raise
            effect = feature_type.effect_text(self.spec.study.type) if self.spec.study.solves(physics) else ''
            raise ResultNotApplicable(
                f"{f'{effect} Its own result' if effect else feature_type.name} is filled only by study types "
                f'{feature_type.studies_text()} solving {physics}, this one is {self.spec.study.type}',
                feature_type.result_studies, effect) from exc
        if isinstance(result, dict) and result.get('export_file'):
            result = run_export(physics, feature, result, self.features)
        followed = (self._parent or self).followed_resonance
        if followed is not None and feature_type.name == 'resonance_table':
            from .resonance_follow import with_followed   # sweeps that follow a resonance only
            result = with_followed(result, followed, physics)
        return plain_scalars(result)

    # ---- derived values ----
    def evaluate(self, expression, selection=(), operation='mean', point='', earlier=None, allowed=None) -> float:
        """Reduce an expression of parameters, x, y (3D: z), t, scalar outputs, output fields and `earlier` {derived
        value name: number} over the window (or a domain selection): 'mean' (area-weighted), 'max', 'min', 'integral'
        (sum of value * cell area), 'mode_volume' (integral / max, or / the value at point), 'at' (the cell holding
        point object `point`) or 'exceeded_level' (the smallest level exceeded over at most `allowed`, an
        exceeded_level.AllowedPart); 3D models: over the window volume; a model with an axisymmetric solver: over ring
        volumes ring_angle r_c dx dy (2 pi, pi at an azimuthal order m != 0: the angle of the physics whose fields it
        reads, ValueError for orders that weigh differently, _ring_angle); polar / spherical: over the core.metric
        sector areas / shell volumes. Every operation but 'at' covers the unfolded selection: the drawn part plus its
        signed images over the mirror faces it reaches (field parities, coordinates reflected), so an odd integrand
        integrates to 0 (FieldAccess._mirror_images). An 'interface' selection reduces one-sided outline samples
        instead (with their images, normal / tangent reflected). Several meshes
        (D3): on the mesh of the first physics (model order) whose fields the expression names, the other fields
        interpolated onto it; a triangle mesh reduces degree-4 quadrature samples, a tetrahedron mesh renderer samples
        at quadrature points (FieldAccess.evaluate of the mesh's kind). On triangles and tetrahedra fields that
        jump at a material outline keep their two sides where the physics tells them apart (fem.outline_fields)."""
        self._require_open()
        if operation not in FIELD_DERIVED_OPERATIONS:
            raise ValueError(f"unknown operation {operation!r} for fields; valid: "
                             f"{', '.join(FIELD_DERIVED_OPERATIONS)}")
        if (operation == 'exceeded_level') != (allowed is not None):
            raise ValueError("operation 'exceeded_level', and no other, needs the allowed part (AllowedPart)")
        compiled = compile_expression(expression)
        view = self._evaluation_view(compiled.names)
        if view is not self:
            return view.evaluate(expression, selection, operation, point, earlier, allowed)
        return self.access.evaluate(compiled, selection, operation, point, earlier, allowed)

    def extreme_position(self, expression):
        """[x, y(, z)] [m] of the sample that held the last evaluate(expression, operation='max' | 'min')."""
        return self._evaluation_view(compile_expression(expression).names).access.extreme_position()

    def _allowed_part(self, derived) -> AllowedPart:
        """The AllowedPart of a derived value of operation 'exceeded_level'."""
        size, fraction = (None if raw is None else evaluate_scalar(raw, self.parameters)
                          for raw in (derived.exceeded_size, derived.exceeded_fraction))
        if (size is None) == (fraction is None):
            raise ValueError("operation 'exceeded_level' needs exceeded_size or exceeded_fraction, one of them")
        if not (size > 0.0 if fraction is None else 0.0 < fraction < 1.0):
            raise ValueError('exceeded_size must be > 0 and exceeded_fraction in (0, 1), got '
                             f'{size if fraction is None else fraction:g}')
        return AllowedPart(size, fraction)

    def derived_value(self, derived, fetch=None, earlier=None, curves=None, at_this_state=False) -> float:
        """Value of a DerivedValueSpec: evaluate() over its selection, or its source (a feature result, or a derived
        curve built from them) reduced by analytic.result_value; fetch('physics.feature') -> result dict (default
        feature_result); earlier: {name: value} of the derived values listed before it (expression names); curves:
        {name: DerivedCurveSpec} of curve sources (default the spec's). Operation 'expression' (source None): one
        float64 number of parameters, scalar outputs, t and earlier. With over_time the extreme of the last run so far
        (run_extremes), at_this_state: the value of the state held now."""
        earlier = earlier or {}
        if derived.over_time and derived.source is None and not at_this_state:
            self._require_open()
            if self.run_extremes is None:
                raise ValueError('over_time: no time-dependent run has followed this value')
            return self.run_extremes.value(derived)
        if derived.source is None and derived.operation == GLOBAL_DERIVED_OPERATION:
            self._require_open()
            names = compile_expression(derived.expression).names
            return evaluate_scalar(derived.expression, self._plain_namespace(names, earlier))
        if derived.source is None:
            allowed = self._allowed_part(derived) if derived.operation == 'exceeded_level' else None
            value = self.evaluate(derived.expression, derived.selection, derived.operation, derived.point, earlier,
                                  allowed)
            if allowed is not None:
                cells = self._evaluation_view(compile_expression(derived.expression).names).access.level_cells
                if cells < FEW_CELLS:
                    self.derived_warning(derived.name)(few_cells_text(cells))
            unbounded = (self.mode_volume_problem(derived.expression)
                         if derived.operation == 'mode_volume' and not derived.point else None)
            if unbounded:
                self.derived_warning(derived.name)(unbounded)
            return value
        if derived.source == SWEEP_SOURCE:
            raise ValueError('a value across the sweep is computed once after it, not from one state')
        if fetch is None:
            fetch = self._feature_result_of_key
        if is_curve_source(derived.source):
            curve = self.spec.derived_curve(derived.source) if curves is None else curves.get(derived.source)
            if curve is None:
                raise KeyError(f'no derived curve named {derived.source!r}')
            result = derived_curve_result(curve, fetch, self.parameters)
        else:
            result = fetch(derived.source)
        return result_value(result, derived, {**earlier, **self.parameters}, self.derived_warning(derived.name))

    def mode_volume_problem(self, expression):
        """Warning text where the maximum of the last evaluate(expression, operation='mode_volume') lies at a sharp
        corner of an outline, on a triangle mesh; None: elsewhere, or another mesh kind."""
        corner = self._evaluation_view(compile_expression(expression).names).access.largest_corner
        return None if corner is None else sharp_corner_text(corner)

    def derived_warning(self, name):
        """warn(text) callback of the derived value `name`: into the build's ModelCheck, one report per value and
        build however often it is read again."""
        check = model_check_of(self.domain)
        return lambda text: check.warn(f"derived value '{name}': {text}", key=('derived value', name))

    def _feature_result_of_key(self, key):
        return self.feature_result(*split_key(key))

    def derived_values(self) -> dict:
        """{name: value} of every DerivedValueSpec (each feature result fetched once, each window field read once:
        shared_field_reads); NaN (and a logged warning) for entries that fail."""
        self._require_open()
        results, fetched = {}, {}

        def fetch(key):
            if key not in fetched:
                fetched[key] = self._feature_result_of_key(key)
            return fetched[key]
        with self.shared_field_reads():
            for derived in self.spec.run_values():
                try:
                    results[derived.name] = self.derived_value(derived, fetch, results)
                except Exception as exc:   # any failure of user input -> NaN, by contract
                    results[derived.name] = math.nan
                    self.context.log('warning', f"derived value '{derived.name}': {exc}", keep=False)
        return results

    def shared_field_reads(self):
        """Context: within the block every 2D tensor window field (state entry or renderer field) is read once per
        (mesh, physics, field) and shared by the evaluations (a pass over several derived values of one state); the
        state must not change inside. Nested blocks share the outer cache."""
        return self._shared_reads('_field_reads')

    def shared_plane_reads(self):
        """Context: within the block a 3D tensor field without a renderer device_plane is rendered once per (mesh,
        physics, component) and every cut / profile slices that volume (one snapshot record of one field: keep the
        block to one component, each held volume is device memory); the state must not change inside."""
        return self._shared_reads('_plane_reads')

    @contextmanager
    def _shared_reads(self, attribute):
        root = self._parent or self
        if getattr(root, attribute) is not None:
            yield
            return
        setattr(root, attribute, {})
        try:
            yield
        finally:
            setattr(root, attribute, None)

    # ---- helpers ----
    def _require_open(self):
        if self.closed or (self._parent is not None and self._parent.closed):
            raise RuntimeError('session closed: its GPU data was released (rebuild or rerun)')

    def _solver(self, physics):
        try:
            return self.physics[physics]
        except KeyError:
            raise KeyError(f"no physics '{physics}'; built: {', '.join(self.physics)}") from None

    def _physics_scalars(self, physics) -> dict:
        """solver.scalars() of the physics plus the feature_scalars of its solver_hooks.ScalarFeature runtime objects
        (feature totals computed on read from the live solution)."""
        solver = self._solver(physics)
        values = dict(solver.scalars())
        for (owner, _), runtime in self.features.items():
            if owner == physics and isinstance(runtime, ScalarFeature):
                values.update(runtime.feature_scalars(solver))
        return values

    def _physics_type(self, physics):
        return self.registry.physics_type(self.spec.physics_by_name(physics).type)

    def _feature_type(self, physics, feature):
        return self._physics_type(physics).feature_type(self.spec.physics_by_name(physics).feature(feature).type)

    def _owner(self, component, physics):
        """Physics providing component (checked when given); ValueError unless exactly one provides it."""
        if physics is not None:
            self.renderer(physics).field_info(component)
            return physics
        owners = [name for name in self.physics if component in self.renderer(name).field_infos]
        if len(owners) != 1:
            raise ValueError(f"field '{component}' is provided by {owners or 'no physics'}; "
                             f"pass physics= (available: {[(p, i.name) for p, i in self.available_fields()]})")
        return owners[0]

    def _axisymmetric_solvers(self, names=()) -> dict:
        """{physics: solver} (build order) of the solvers with `axisymmetric` set among the physics whose output fields
        `names` read (none read: the physics on this view's mesh), so a planar physics of a mixed model keeps plain
        areas."""
        read = {self._field_names[name][0] for name in names if name in self._field_names}
        if not read:
            read = {physics for physics in self.physics
                    if self.sim.domain_of(physics).mesh_name == self.domain.mesh_name}
        return {physics: solver for physics, solver in self.physics.items()
                if physics in read and getattr(solver, 'axisymmetric', False)}

    def _has_axisymmetric_solver(self, names=()):
        """True when an evaluation of `names` weighs by ring volumes ring_angle r_c (_axisymmetric_solvers)."""
        return bool(self._axisymmetric_solvers(names))

    def _ring_angle(self, names=()):
        """Ring angle [rad] an evaluation of `names` weighs its (r, z) rings by: the `ring_angle` (core.metric.
        ring_angle: 2 pi, pi at an azimuthal order m != 0, symmetry 2.14) of the axisymmetric solvers whose fields the
        names read (none read: of every one on this view's mesh, _axisymmetric_solvers); a solver without one (the BOR
        EM solvers) counts 2 pi, and pi wins when one of them solves m != 0 (a type without the azimuthal_order
        setting, e.g. magnetic, read with an order-m one). ValueError when physics holding the azimuthal_order setting
        weigh differently (definition_helpers.ring_angle_conflict, the rule validate refuses such a derived value by;
        reachable only for an ORDER_SPLIT_READERS pair, e.g. the m = 0 and m = 2 solids of one Brillouin beam): such a
        value must read the fields of one of them."""
        angles = {physics: float(getattr(solver, 'ring_angle', 2.0 * math.pi))
                  for physics, solver in self._axisymmetric_solvers(names).items()}
        ordered = {physics: angle for physics, angle in angles.items()
                   if holds_azimuthal_order(self._physics_type(physics))}
        problem = ring_angle_conflict(ordered, any(name in self._field_names for name in names),
                                      self.domain.mesh_name)
        if problem:
            raise ValueError(problem)
        return min(angles.values(), default=2.0 * math.pi)

    def _plain_namespace(self, names, earlier=None):
        """Mesh-free part of an evaluation namespace: parameters, earlier derived values {name: float}, solver scalars
        (floats) and t."""
        namespace = {name: self.parameters[name] for name in names if name in self.parameters}
        namespace.update({name: float(value) for name, value in (earlier or {}).items()
                          if name in names and name not in namespace})
        solver_scalars = {}
        for name in names:
            if name in namespace or name not in self._scalar_names:
                continue
            physics, scalar = self._scalar_names[name]
            if physics not in solver_scalars:
                solver_scalars[physics] = self._physics_scalars(physics)
            if scalar not in solver_scalars[physics]:
                reported = ', '.join(sorted(solver_scalars[physics])) or 'none'
                raise ScalarNotReported(f"scalar output '{name}' has no value after this run (physics '{physics}' "
                                        f"reports: {reported})")
            namespace[name] = float(solver_scalars[physics][scalar])
        if 't' in names and 't' not in namespace:
            namespace['t'] = self.time
        return namespace


def earlier_derived_names(spec, derived):
    """Names of the derived values listed before `derived` that its expression references (empty on bad syntax)."""
    index = next(index for index, other in enumerate(spec.derived_values) if other is derived)
    earlier = {other.name for other in spec.derived_values[:index]}
    try:
        names = derived_names(derived)
    except ExpressionError:
        return frozenset()
    return frozenset(names & earlier)
