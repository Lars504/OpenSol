"""One model's CPU estimate sequence (ModelEstimates): parameters and geometry resolved once, the used meshes, the memory
estimate fitted to the budgets (plain roles), and the run-time estimates; a stage that raised keeps its message
(StageError) for validate, the build, api check and the GUI to report."""
import os
import traceback
from dataclasses import dataclass, field

from ..core import host_memory
from .expressions import error_message
from .geometry import resolve_geometry
from .meshing import (MESH_ESTIMATE_ERRORS, awaits_built_mesh, backend_memory, estimate_memory, estimate_mesh,
                      fitted_memory_estimate, missing_fills, with_built_counts, with_known_fills)
from .reference_parameters import model_parameters
from .schema import get_registry, solver_backend
from .switches import with_switches

MEMORY_OWNER = 'the memory estimate'           # internal_error_text owners of the stages (validate reports them)
MESH_OWNER = 'the mesh estimate'
TIME_OWNER = 'the run-time estimate'
OVERHEADS_OWNER = 'the run-time overheads estimate'
# a factor fill on triangles is counted only when the model at its upper bound takes more than this share of a budget
# (it would warn from validate.MEMORY_WARN_FRACTION)
BOUND_FITS_FRACTION = 0.5


def internal_error_text(owner, exc):
    """Issue text for an exception raised inside a definition callback: type, message and raising file:line."""
    frames = traceback.extract_tb(exc.__traceback__)
    location = f' ({os.path.basename(frames[-1].filename)}:{frames[-1].lineno})' if frames else ''
    return f'internal error in {owner}: {type(exc).__name__}: {exc}{location}'


class StageError(str):
    """Message of an estimate stage that raised (the str value is the Issue text). internal: the exception was no
    MESH_ESTIMATE_ERRORS model error but an estimator / callback bug (text of internal_error_text); type_name: the
    exception's class name ('' for a message handed in as text)."""

    def __new__(cls, text, internal=False, type_name=''):
        error = super().__new__(cls, text)
        error.internal = internal
        error.type_name = type_name
        return error

    def typed_text(self) -> str:
        """'<type>: <message>' of a model error (an internal one names its type already)."""
        return str(self) if self.internal or not self.type_name else f'{self.type_name}: {self}'


def stage_error(owner, exc, report_internal=None) -> StageError:
    """StageError of exc raised in the stage `owner` names; called inside its except block, where an internal error is
    also handed to report_internal(exc) (GUI: sys.excepthook, the traceback to the Messages tab). Only text is kept,
    never the exception (its frames)."""
    if isinstance(exc, MESH_ESTIMATE_ERRORS):
        return StageError(error_message(exc), type_name=type(exc).__name__)
    if report_internal is not None:
        report_internal(exc)
    return StageError(internal_error_text(owner, exc), internal=True, type_name=type(exc).__name__)


@dataclass(frozen=True, eq=False)
class EstimateInputs:
    """Partial evaluation every stage shares: parameter values ({name: message} of the failing ones), the resolved
    geometry (failing objects and their dependents skipped, {name: message}) and {name: message} of the parameters
    without a value that references alone read (reference_parameters: no errors)."""
    parameters: dict
    parameter_errors: dict
    shapes: dict
    geometry_errors: dict
    unavailable: dict = field(default_factory=dict)


def estimate_inputs(spec, evaluated=None) -> EstimateInputs:
    """EstimateInputs of spec; evaluated: the caller's (values, errors) of evaluate_parameters in partial mode."""
    unavailable = {}
    if evaluated is None or evaluated[1]:
        errors = {}
        evaluated = (model_parameters(spec, errors, unavailable), errors)
    parameters, parameter_errors = evaluated
    parameters = with_switches(spec, parameters)   # their names stand in feature values (model.switches)
    geometry_errors = {}
    shapes = resolve_geometry(spec, parameters, errors=geometry_errors)
    return EstimateInputs(parameters, parameter_errors, shapes, geometry_errors, unavailable)


def mesh_stage(spec, registry, inputs, name, report_internal=None) -> tuple:
    """(meshing.estimate_mesh of mesh `name` on inputs, None), or (None, StageError) when it raises (a crashing
    definition callback, e.g. domain_requirements, is internal)."""
    try:
        return estimate_mesh(spec, inputs.parameters, registry, name, inputs.shapes), None
    except Exception as exc:   # kept as the mesh's StageError: validate reports it at ('mesh', name)
        return None, stage_error(MESH_OWNER, exc, report_internal)


def count_factor_pairs(spec, mesh_name, counts) -> None:
    """Count the factor entries that the memory estimate of the model asks of the built mesh `mesh_name`
    (meshing.built_mesh_counts: kept in their dissection): on the worker, so that a GUI's thread only reads them."""
    estimates = estimate_model(spec, memory=False)
    mesh = estimates.meshes.get(mesh_name)
    if mesh is not None:
        estimates.with_meshes({**estimates.estimated_meshes(), mesh_name: with_built_counts(mesh, counts)})


@dataclass(frozen=True)
class TimeResult:
    """A run-time stage: its TimeEstimate (None: message says why, e.g. no machine profile, or error what raised)."""
    estimate: object = None
    message: str = ''
    error: StageError | None = None


@dataclass(frozen=True, eq=False)
class ModelEstimates:
    """estimate_model's result, read only. memory is None when a mesh failed (mesh_errors) or estimate_memory raised
    (memory_error); a fit that raised (fit_error) leaves memory = study_memory and no plain roles. The time stages run
    on first call and are kept (the GUI caches one ModelEstimates per revision and budget)."""
    spec: object
    registry: object
    memory_budget: object          # GPU budget [bytes] the fit judged (None: no GPU fit)
    host_budget: object            # host budget [bytes] of the fit (None: the available RAM)
    inputs: EstimateInputs
    meshes: dict                   # used mesh name -> estimate, None when it failed (spec.used_meshes order)
    mesh_errors: dict              # used mesh name -> StageError, None for an estimated mesh
    study_memory: object = None    # estimate_memory with the study's own solvers (the build-time estimate prices it)
    memory: object = None          # meshing.fitted_memory_estimate of study_memory
    memory_parts: dict = field(default_factory=dict)     # {used mesh: its part of memory} (transfers excluded)
    physics_parts: dict = field(default_factory=dict)    # {physics: its own and its features' part of memory}
    plain_roles: frozenset = frozenset()
    memory_error: StageError | None = None
    fit_error: StageError | None = None
    report_internal: object = None
    _times: dict = field(default_factory=dict, repr=False)   # memo of the time stages

    @property
    def parameters(self) -> dict:
        return self.inputs.parameters

    @property
    def shapes(self) -> dict:
        return self.inputs.shapes

    @property
    def meshes_ok(self) -> bool:
        """True when every used mesh is estimated (and there is one)."""
        return bool(self.meshes) and all(mesh is not None for mesh in self.meshes.values())

    def estimated_meshes(self) -> dict:
        """{used mesh name: estimate} of the meshes that estimated."""
        return {name: mesh for name, mesh in self.meshes.items() if mesh is not None}

    def first_mesh_error(self):
        """StageError of the first failed used mesh, None without one."""
        return next((error for error in self.mesh_errors.values() if error is not None), None)

    def awaits_built_meshes(self) -> bool:
        """True when an element mesh is not yet counted on its built mesh (meshing.awaits_built_mesh)."""
        return self.meshes_ok and any(awaits_built_mesh(mesh) for mesh in self.meshes.values())

    def with_meshes(self, meshes) -> 'ModelEstimates':
        """The memory stages again on these inputs and budgets with meshes {used mesh name: estimate} (e.g.
        meshing.built_mesh_estimates: the counts a memory judgement is final on)."""
        return estimate_model(self.spec, self.registry, self.memory_budget, self.host_budget, inputs=self.inputs,
                              meshes=meshes, report_internal=self.report_internal)

    # ---- run time (model.time_estimate) ----
    def study_time(self) -> TimeResult:
        """estimate_time of the whole study (every sweep value / parity sector run) on these meshes; error: the first
        failed mesh, or what raised."""
        return self._memo(('study_time',), self._study_time)

    def study_overheads(self, save_arrays=True) -> tuple:
        """(estimate_overheads {'build', 'output'} of the whole study, StageError or None); {} without a profile."""
        return self._memo(('study_overheads', bool(save_arrays)), lambda: self._study_overheads(save_arrays))

    def run_time(self) -> TimeResult:
        """estimate_time per_run (one study run: counters kept) on these meshes, plain roles and physics parts;
        error: what raised, or the failed mesh / memory stage."""
        return self._memo(('run_time',), self._run_time)

    def run_overheads(self, kept_mesh_keys=None) -> tuple:
        """(estimate_overheads per_run on study_memory, StageError or None); kept_mesh_keys: of
        meshing.kept_element_mesh_keys (a kept element mesh is not meshed again)."""
        key = ('run_overheads', tuple(sorted((kept_mesh_keys or {}).items())))
        return self._memo(key, lambda: self._run_overheads(kept_mesh_keys))

    def _memo(self, key, compute):
        if key not in self._times:
            self._times[key] = compute()
        return self._times[key]

    def _study_runs(self):
        """time_estimate.estimated_runs (each run's meshes once, for both study estimates) with a machine profile,
        else None (estimate_time then needs none)."""
        from .time_estimate import estimated_runs, stored_profile
        if 'runs' not in self._times:
            self._times['runs'] = (estimated_runs(self.spec, self.parameters, self.registry, self.meshes)
                                   if stored_profile(solver_backend(self.spec))[0] is not None else None)
        return self._times['runs']

    def _study_time(self):
        from .time_estimate import estimate_time
        if not self.meshes_ok:
            return TimeResult(error=self.first_mesh_error())
        try:
            estimate, message = estimate_time(self.spec, self.parameters, self.registry, self.meshes,
                                              runs=self._study_runs())
        except Exception as exc:   # kept: every reader shows it
            return TimeResult(error=stage_error(TIME_OWNER, exc, self.report_internal))
        return TimeResult(estimate, '' if estimate is not None else message)

    def _study_overheads(self, save_arrays):
        from .time_estimate import estimate_overheads
        if not self.meshes_ok:
            return {}, self.first_mesh_error()
        try:
            return estimate_overheads(self.spec, self.parameters, self.registry, self.meshes, save_arrays=save_arrays,
                                      runs=self._study_runs()), None
        except Exception as exc:   # kept: every reader shows it
            return {}, stage_error(OVERHEADS_OWNER, exc, self.report_internal)

    def _run_time(self):
        from .time_estimate import estimate_time
        if self.memory is None:   # meshes or memory failed (or not estimated: memory=False)
            return TimeResult(message='no memory estimate', error=self.first_mesh_error() or self.memory_error)
        try:
            estimate, message = estimate_time(self.spec, self.parameters, self.registry, self.meshes, per_run=True,
                                              shapes=self.shapes, plain_roles=self.plain_roles,
                                              memory_parts=self.physics_parts)
        except Exception as exc:   # kept: every reader shows it
            return TimeResult(error=stage_error(TIME_OWNER, exc, self.report_internal))
        return TimeResult(estimate, '' if estimate is not None else message)

    def _run_overheads(self, kept_mesh_keys):
        from .time_estimate import estimate_overheads
        if self.study_memory is None:
            return {}, self.first_mesh_error() or self.memory_error
        try:
            return estimate_overheads(self.spec, self.parameters, self.registry, self.meshes, per_run=True,
                                      kept_mesh_keys=kept_mesh_keys, shapes=self.shapes,
                                      memory=self.study_memory), None
        except Exception as exc:   # kept: every reader shows it
            return {}, stage_error(OVERHEADS_OWNER, exc, self.report_internal)


def estimate_model(spec, registry=None, memory_budget=None, host_budget=None, *, inputs=None, meshes=None,
                   mesh_errors=None, memory=True, report_internal=None) -> ModelEstimates:
    """ModelEstimates of spec (CPU only): inputs (None: estimate_inputs here), every used mesh (meshes / mesh_errors:
    given estimates / failure texts {name: ...}, or one of the default mesh; a given estimate wins over a text; the
    others estimated here), then, with every mesh estimated and memory True, estimate_memory and
    fitted_memory_estimate against memory_budget [bytes] (None: no GPU fit) and host_budget [bytes] (None: the
    available RAM). Never raises for a stage: its StageError is kept (report_internal: of stage_error)."""
    registry = get_registry() if registry is None else registry
    inputs = estimate_inputs(spec) if inputs is None else inputs
    names = [mesh_spec.name for mesh_spec in spec.used_meshes()]
    default = names[0] if names else ''
    given = (meshes if isinstance(meshes, dict) else {} if meshes is None
             else {getattr(meshes, 'name', default): meshes})
    given_errors = mesh_errors if isinstance(mesh_errors, dict) else {default: mesh_errors} if mesh_errors else {}
    estimates, errors = {}, {}
    for name in names:
        estimate, error = given.get(name), given_errors.get(name) or None
        if estimate is None and error is None:
            estimate, error = mesh_stage(spec, registry, inputs, name, report_internal)
        estimates[name] = estimate
        errors[name] = (None if estimate is not None
                        else error if isinstance(error, StageError) else StageError(str(error)))
    stages = {}
    if memory and estimates and all(mesh is not None for mesh in estimates.values()):
        stages = _memory_stages(spec, registry, inputs, estimates, memory_budget, host_budget, report_internal)
    return ModelEstimates(spec=spec, registry=registry, memory_budget=memory_budget, host_budget=host_budget,
                          inputs=inputs, meshes=estimates, mesh_errors=errors, report_internal=report_internal,
                          **stages)


def _memory_stages(spec, registry, inputs, meshes, memory_budget, host_budget, report_internal) -> dict:
    """ModelEstimates fields of estimate_memory (parts per mesh and physics) and its fit to the budgets: on the upper
    bounds of the factor fills not counted by now (meshing.with_known_fills) where they fit easily, else counted."""
    known = with_known_fills(meshes)
    stages = _fitted_stages(spec, registry, inputs, known, memory_budget, host_budget, report_internal)
    if (not any(missing_fills(mesh) for mesh in known.values())
            or _fits_easily(spec, stages, memory_budget, host_budget)):
        return stages
    return _fitted_stages(spec, registry, inputs, meshes, memory_budget, host_budget, report_internal)


def _fits_easily(spec, stages, memory_budget, host_budget) -> bool:
    """Whether the estimate, its fitted one and the last pass of an eigen search that may repeat itself stay below
    BOUND_FITS_FRACTION of the budgets (the available RAM where none is given). Never with a cuDSS factor: the run
    compares the estimate of these with what they took."""
    available = host_memory.available_bytes() if host_budget is None else host_budget
    if 'memory' not in stages or available is None:
        return False
    for memory in (stages['study_memory'], stages['memory']):
        if memory.external_peak:
            return False
        searches = [search for _, search in memory.widest_searches()]
        held = backend_memory(spec, memory)
        host = held.host + max((search.host_bytes for search in searches), default=0)
        device = held.device_peak + max((search.device_bytes for search in searches), default=0)
        if host > BOUND_FITS_FRACTION * available:
            return False
        if memory_budget and solver_backend(spec) != 'cpu' and device > BOUND_FITS_FRACTION * memory_budget:
            return False
    return True


def _fitted_stages(spec, registry, inputs, meshes, memory_budget, host_budget, report_internal) -> dict:
    """ModelEstimates fields of estimate_memory and its fit on these meshes."""
    parts, physics_parts = {}, {}
    try:
        study_memory = estimate_memory(spec, inputs.parameters, registry, meshes, by_mesh=parts,
                                       by_physics=physics_parts, shapes=inputs.shapes)
    except Exception as exc:   # kept: validate reports an internal one at ('meshes',), a model error at its node
        return {'memory_error': stage_error(MEMORY_OWNER, exc, report_internal)}
    fitted_parts, fitted_physics = dict(parts), dict(physics_parts)
    try:
        fitted, roles = fitted_memory_estimate(spec, inputs.parameters, registry, meshes, memory_budget,
                                               estimate=study_memory, by_mesh=fitted_parts, shapes=inputs.shapes,
                                               host_budget=host_budget, by_physics=fitted_physics)
    except Exception as exc:   # kept: the study's own estimate stands, validate reports an internal one
        return {'study_memory': study_memory, 'memory': study_memory, 'memory_parts': parts,
                'physics_parts': physics_parts, 'fit_error': stage_error(MEMORY_OWNER, exc, report_internal)}
    return {'study_memory': study_memory, 'memory': fitted, 'memory_parts': fitted_parts,
            'physics_parts': fitted_physics, 'plain_roles': frozenset(roles)}
