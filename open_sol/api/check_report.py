"""check (the CPU-only model report: issues, meshes, memory, run-time, study and solver estimates -> check.json) and
profile_machine (the machine profile of the run-time estimate)."""
import math
from pathlib import Path

from .. import __version__
from ..core.backend import default_backend_name, gpu_available
from ..core.constants import TENSOR_MESH, TETRAHEDRON_MESH
from ..core.gpu_memory import format_bytes
from ..core.memory_shortage import shortage_of
from ..core.time_estimate import format_seconds
from ..core.time_profile import profile_path, profile_text, run_profile
from ..core.wavelengths import resolved_wavelengths
from ..io.results_io import write_json
from ..model.estimates import estimate_model
from ..model.expressions import error_message
from ..model.meshing import (built_mesh_estimates, has_estimated_counts, line_block_hint, mesh_transfers, mesh_values,
                             physics_settings)
from ..model.parameter_study import planned_runs
from ..model.schema import (FREQUENCY_DOMAIN_STUDY, ISSUE_LEVELS, Issue, get_registry, resolve_values,
                            resolved_solvers, solver_backend)
from ..model.time_estimate import meshing_seconds
from ..model.time_stages import common_ticks, planned_steps
from ..model.validate import over_on_estimated_counts, validate
from ..solvers.roles import resolved_precision
from .common import _apply_backend, _as_spec, _issue_record, _model_file, apply_parameters


# ---- machine profile (run-time estimates) ----
def profile_machine(backend=None, quick=False, progress=print) -> dict:
    """Measure and store the machine profile of the run-time estimate for the backend ('gpu' / 'cpu'; None = the
    default backend) in time_profiles/ next to the package (OPEN_SOL_PROFILE_DIR overrides): ~30 s, quick ~10 s
    (coarser curves). progress(text) per benchmark (None: silent). Returns the profile record {key, date, quick,
    text, path}."""
    backend = backend or default_backend_name()
    progress = {False: None, True: print}[progress] if isinstance(progress, bool) else progress
    profile = run_profile(backend, quick=quick, progress=progress)
    return dict(profile.record(), text=profile_text(profile), path=profile_path(backend))


# ---- check ----
# check builds the element meshes of a run whose estimate rests on guessed elements from this many seconds on
# (max_wall_time: from it on, where shorter), when making them is estimated to take at most this share of the run
MESH_FOR_TIME_SECONDS = 10.0
MESH_FOR_TIME_SHARE = 0.1


def check(spec, out_dir=None, parameters=None, memory_budget=None, host_budget=None, backend=None,
          max_wall_time=None) -> dict:
    """CPU-only report of a spec (a ModelSpec, a dict in the form of the model file, or the path of one): issues, mesh,
    memory and run-time estimates, time step and step count; out_dir -> <out_dir>/check.json. parameters {name:
    expression} overrides parameter expressions (an unknown name is an issue at ('parameters',)); memory_budget
    [bytes] (e.g. a run's summary gpu_budget) adds the GPU memory check, host_budget [bytes] (e.g.
    core.host_memory.available_bytes(); the CLI passes it) the host RAM check (a budget or direct-solver size limit
    exceeded on estimated element counts: the triangle / tetrahedron meshes are built first and the report is on
    their counts, as a build judges; also for a run estimated to take long on guessed counts, which costs the mesher's
    time, at most a tenth of the run: _long_on_guessed_counts; a mesh whose gmsh result is in the mesh cache is always
    counted itself);
    backend ('auto' | 'gpu' | 'cpu') overrides solver_defaults.backend;
    max_wall_time [s]: a warning when the estimated run time exceeds it."""
    registry = get_registry()
    meshes, mesh_errors, study, memory, solvers, transfers = {}, {}, None, None, None, []
    time_record = time_missing = None   # the estimate, or why there is none (without a machine profile: the command)
    by_mesh = {}   # mesh name -> MemoryEstimate (check.json meshes gpu_bytes / host_bytes)
    override_issues = []
    try:
        model_spec = _as_spec(spec)
    except ValueError as exc:   # invalid content (JSON, keys, version) is a model error, not an exception
        model_spec = None
        issues = [Issue('error', ('model',), error_message(exc))]
    if model_spec is not None:
        _apply_backend(model_spec, backend)
        try:
            apply_parameters(model_spec, parameters)
        except KeyError as exc:   # reported, then the spec is checked without the overrides
            override_issues = [Issue('error', ('parameters',), error_message(exc))]
        # one estimate sequence (D1 4b: the build's fit guard) for validate and the report; a failed stage is
        # validate's to report
        estimates = estimate_model(model_spec, registry, memory_budget, host_budget)
        cache_issues = []
        if estimates.meshes_ok and estimates.awaits_built_meshes():   # a mesh made before: always its own counts
            at_hand, mesher_issue = _built_mesh_estimates(model_spec, registry, estimates, cached_only=True)
            estimates = estimates if at_hand is None else at_hand
            cache_issues = [] if mesher_issue is None else [mesher_issue]
        if estimates.meshes_ok:
            transfers = mesh_transfers(model_spec, registry, estimates.meshes)

        def validated():
            return override_issues + cache_issues + validate(model_spec, registry, memory_budget=memory_budget,
                                                             host_budget=host_budget, estimates=estimates)

        issues = validated()
        over = over_on_estimated_counts(model_spec, estimates.meshes, estimates.study_memory, memory_budget,
                                        host_budget)   # study_memory: the fit may have left a factor out on them
        if ((over or any(issue.awaits_mesh for issue in issues)
             or _long_on_guessed_counts(model_spec, estimates, max_wall_time))
                and not any(issue.level == 'error' for issue in issues)):
            built, mesher_issue = _built_mesh_estimates(model_spec, registry, estimates)
            if mesher_issue is None:
                estimates = built
                issues = validated()
            else:
                issues.append(mesher_issue)
        if solver_backend(model_spec) == 'gpu' and not gpu_available():   # a valid model, but not on this machine
            issues.append(Issue('warning', ('solvers',), "backend 'gpu' but this machine has no usable GPU (cupy and "
                                                         "a CUDA device): a run here fails at its start; use backend "
                                                         "'cpu' or 'auto'"))
        parameter_values, meshes = estimates.parameters, estimates.estimated_meshes()
        unbuilt = [name for name, estimate in meshes.items() if has_estimated_counts(estimate)]
        if unbuilt and not any(issue.level == 'error' for issue in issues):
            which = ('the mesh is' if len(meshes) == 1 else   # names only where there is a choice
                     f"{'the mesh' if len(unbuilt) == 1 else 'the meshes'} {', '.join(map(repr, unbuilt))} "
                     f"{'is' if len(unbuilt) == 1 else 'are'}")
            issues.append(Issue('info', ('mesh',), f'{which} built at the start of the run. The number of elements '
                                                   'here is an estimate, and problems of the mesher (outlines it '
                                                   'cannot follow, curved elements that fold) show only then'))
        mesh_errors = {name: str(error) for name, error in estimates.mesh_errors.items() if error is not None}
        memory = estimates.memory
        by_mesh = estimates.memory_parts if memory is not None else {}
        study = _study_estimate(model_spec, registry, parameter_values, list(meshes.values()))
        solvers = _solver_report(model_spec, registry, parameter_values, estimates.plain_roles)
        if estimates.meshes_ok and memory is not None:
            time_record, time_issue = _time_report(
                estimates, max_wall_time, any(issue.level == 'error' for issue in issues))
            if time_record is None:
                time_missing = time_issue.message
            issues.append(time_issue)
            issues.extend(_widest_search_issues(memory, solver_backend(model_spec), memory_budget, host_budget))
        elif estimates.memory_error is not None:   # its Issue: validate's
            time_missing = f'no memory estimate: {estimates.memory_error}'
    counts = {level: sum(1 for issue in issues if issue.level == level) for level in ISSUE_LEVELS}
    used = [] if model_spec is None else model_spec.used_meshes()
    default_name = used[0].name if used else None   # 'mesh' / 'mesh_error': the first used mesh
    report = {
        'open_sol_version': __version__,
        'status': 'errors' if counts['error'] else ('warnings' if counts['warning'] else 'ok'),
        'model': {'title': None if model_spec is None else model_spec.title, 'file': _model_file(spec)},
        'n_errors': counts['error'], 'n_warnings': counts['warning'], 'n_infos': counts['info'],
        'issues': [_issue_record(issue) for issue in issues],
        'mesh': _mesh_record(meshes.get(default_name)),
        'mesh_error': mesh_errors.get(default_name),
        'meshes': [] if model_spec is None else _mesh_records(model_spec, parameter_values, meshes, mesh_errors,
                                                              by_mesh),
        'transfers': transfers,
        'study': study,
        'memory_estimate': None if memory is None else {**memory.as_dict(), 'budget': memory_budget,
                                                        'host_budget': host_budget},
        'time_estimate': time_record,
        'solvers': solvers,
        'time_estimate_missing': time_missing,
    }
    if out_dir is not None:
        write_json(Path(out_dir) / 'check.json', report)
    return report


def _long_on_guessed_counts(spec, estimates, max_wall_time=None) -> bool:
    """Whether the run-time estimate rests on guessed element counts, is long (MESH_FOR_TIME_SECONDS, or above
    max_wall_time) and meshing costs little beside it (MESH_FOR_TIME_SHARE)."""
    if not estimates.meshes_ok or estimates.memory is None:
        return False
    estimate = estimates.study_time().estimate
    if estimate is None or not estimate.guessed_meshes:
        return False
    limit = min(MESH_FOR_TIME_SECONDS, math.inf if max_wall_time is None else float(max_wall_time))
    return estimate.seconds_guess >= limit and MESH_FOR_TIME_SHARE * estimate.seconds_guess >= meshing_seconds(
        spec, estimates.parameters, estimates.meshes, estimates.shapes)


def _built_mesh_estimates(spec, registry, estimates, cached_only=False):
    """(estimates on the built element meshes, None) for the final memory / size judgement of check
    (meshing.built_mesh_estimates, then ModelEstimates.with_meshes; cached_only: the meshes that need no mesher run,
    `estimates` itself without any), or (None, the error Issue of a mesher failure)."""
    try:
        built = built_mesh_estimates(spec, estimates.parameters, registry, estimates.meshes, estimates.shapes,
                                     cached_only=cached_only)
    except Exception as exc:   # a mesher failure (gmsh, a refused geometry) is reported, never raised
        return None, Issue('error', ('meshes',), 'the element meshes could not be built for the size, memory '
                                                 f'and run-time checks: {error_message(exc)}', memory=shortage_of(exc))
    if all(built[name] is mesh for name, mesh in estimates.meshes.items()):
        return estimates, None
    return estimates.with_meshes(built), None


def _time_report(estimates, max_wall_time=None, model_errors=False):
    """(check.json time_estimate record or None, its Issue): info with the estimate text (and the build of every run,
    meshing included), or why there is none; a warning when the estimated run time exceeds max_wall_time (in stronger
    words when even its low end does) or when the estimate failed though the model has no errors."""
    result = estimates.study_time()
    if result.error is not None:   # the memory was estimated on the same values: a fault of a recipe, not of the model
        return None, Issue('info' if model_errors else 'warning', ('study',), f'run time not estimated: {result.error}')
    estimate = result.estimate
    if estimate is None:
        return None, Issue('info', ('study',), result.message)
    record = dict(estimate.as_dict(), build=None)
    overheads, overheads_error = estimates.study_overheads()   # a failure costs only this part
    build_part = overheads.get('build')
    build_text = '' if overheads_error is None else f'; build not estimated: {overheads_error}'
    if build_part is not None:
        record['build'] = build_part.as_dict()
        build_text = f'; build estimated {format_seconds(build_part.seconds_guess)}' + (
            f" without {', '.join(build_part.not_estimated)}" if build_part.not_estimated else '')
    if max_wall_time is not None and estimate.seconds_guess > float(max_wall_time):
        limit = f'max_wall_time {format_seconds(float(max_wall_time))}'
        return record, Issue('warning', ('study',), f'{estimate.text()}: ' + (
            f'even the shortest estimate exceeds {limit}' if estimate.seconds_low > float(max_wall_time) else
            f'the run probably takes longer than {limit}'))
    return record, Issue('info', ('study',), estimate.text(count=3) + build_text)


def _widest_search_issues(memory, backend, memory_budget, host_budget) -> list:
    """What a resonance search that repeats itself with more eigenvalues takes at its peak, per search that may: a
    warning when that exceeds a budget."""
    issues = []
    for owner, search in memory.widest_searches():
        wide = {'host': memory.host + search.host_bytes, 'gpu': memory.device_peak + search.device_bytes}
        text = f'{format_bytes(memory.host)} of main memory'
        wide_text = format_bytes(wide['host'])
        if backend == 'gpu':
            text += f' and {format_bytes(memory.device_peak)} of GPU memory'
            wide_text += f" and {format_bytes(wide['gpu'])}"
        over = [name for name, need, budget in (('main memory', wide['host'], host_budget),
                                                ('GPU memory', wide['gpu'] if backend == 'gpu' else 0, memory_budget))
                if budget is not None and need > budget]
        issues.append(Issue(
            'warning' if over else 'info', ('study',),
            f'{owner}: the model needs about {text} while the first pass of the resonance search runs. When too few '
            'resonances are left (a minimum quality factor, modes of the absorbing layers), the search repeats itself '
            f'up to {search.passes - 1} times, for up to {search.eigenvalues} eigenvalues, and then needs up to '
            f'{wide_text}' + (f", more than the free {' and '.join(over)}" if over else '')))
    return issues


def _solver_report(spec, registry, parameters, plain_roles=frozenset()):
    """check.json 'solvers' block: per physics the resolved role solvers {role: {type, solver (node or None), backend,
    precision, settings}} of the study, None for a physics whose solvers do not resolve (validate reports it)."""
    backend = solver_backend(spec)
    report = {}
    for physics_spec in spec.physics:
        try:
            resolved = resolved_solvers(spec, registry, physics_spec, spec.study.type, parameters, plain_roles)
        except Exception:   # unknown type / node, bad settings or a crashing callback: validate reports each
            report[physics_spec.name] = None
            continue
        report[physics_spec.name] = {
            role: {'type': entry.solver_type.name, 'solver': entry.node, 'backend': backend,
                   'precision': resolved_precision(entry.solver_type, entry.values), 'settings': dict(entry.values)}
            for role, entry in resolved.items()}
    return report


def _study_estimate(spec, registry, parameters, meshes):
    """check.json 'study' block: smallest time step (Courant dt of the estimated meshes, time_step of time-stepping
    physics), the number of steps (duration / dt per sweep value) and of frequency_domain wavelengths; None for what
    cannot be resolved."""
    try:
        study_type = registry.study_type(spec.study.type)
    except Exception:   # unknown study type: validate reports it
        study_type = None
    time_steps = [float(mesh.dt) for mesh in meshes if mesh.dt is not None]
    if study_type is None or study_type.requires_time_stepping:   # other studies force steady physics (no time_step)
        for physics_spec in spec.physics:
            try:
                physics_type = registry.physics_type(physics_spec.type)
                settings = physics_settings(physics_type, physics_spec, parameters)
                steps_in_time = physics_type.steps_in_time is not None and physics_type.steps_in_time(settings)
            except Exception:   # unknown type, bad settings or a crashing callback: validate reports each of them
                continue
            time_step = settings.get('time_step')
            if steps_in_time and isinstance(time_step, (int, float)) and not isinstance(time_step, bool):
                time_steps.append(float(time_step))
    dt_estimate = min(time_steps) if time_steps else None
    try:
        study_values = {} if study_type is None else resolve_values(study_type.params, spec.study.settings, parameters)
    except Exception:   # bad settings: validate reports them
        study_values = {}
    duration = study_values.get('duration')
    n_steps = (planned_steps(study_values, dt_estimate, common_ticks(spec))
               if dt_estimate and isinstance(duration, (int, float)) else None)
    n_wavelengths = (len(resolved_wavelengths(study_values))
                     if spec.study.type == FREQUENCY_DOMAIN_STUDY and study_values else None)
    sweep = spec.study.sweep
    n_sweep_values = 1 if sweep is None else (len(sweep.point_values()) or None)
    n_parameter_runs = planned_runs(spec)
    total_steps = (None if n_steps is None or n_sweep_values is None
                   else n_steps * n_sweep_values * n_parameter_runs)
    return {'type': spec.study.type, 'dt_estimate': dt_estimate, 'n_steps': n_steps,
            'n_sweep_values': n_sweep_values, 'n_parameter_runs': n_parameter_runs, 'total_steps': total_steps,
            'n_wavelengths': n_wavelengths}


def _mesh_record(mesh):
    """check.json 'mesh' block of a MeshEstimate / TriangleMeshEstimate / TetrahedronMeshEstimate (None when the
    estimate failed); an element mesh has nx / ny null and its element / node / edge (tetrahedra: face) counts."""
    if mesh is None:
        return None
    record = {'name': mesh.name, 'kind': mesh.kind, 'n_cells': mesh.n_cells, 'dx_min': mesh.dx_min,
              'dx_max': mesh.dx_max, 'dt': mesh.dt, 'npml_sides': dict(mesh.npml_sides), 'uniform': mesh.uniform,
              'note': mesh.note, 'wavelength_min': mesh.wavelength_min, 'wavelength_source': mesh.wavelength_source,
              'auto_rule': mesh.auto_rule, 'custom_axes': list(mesh.custom_axes),
              'line_blocks': {axis: list(layout) for axis, layout in mesh.line_blocks.items()},
              'line_block_hint': line_block_hint(mesh)}
    if mesh.kind == TENSOR_MESH:
        return {'nx': mesh.nx, 'ny': mesh.ny, 'nz': mesh.nz, **record}
    return {'nx': None, 'ny': None, 'nz': 1, **record, 'n_elements': mesh.n_elements, 'n_nodes': mesh.n_nodes,
            'n_edges': mesh.n_edges, 'pml_widths': dict(mesh.sizing.pml_widths),
            **({'n_faces': mesh.n_faces} if mesh.kind == TETRAHEDRON_MESH else {})}


def _mesh_records(spec, parameters, meshes, mesh_errors, by_mesh):
    """check.json 'meshes': per MeshSpec {name, kind, mode, shape ([nx, ny(, nz)] or null), elements (triangles /
    tetrahedra / a film_only mesh: triangles that may carry the film, else null), cells, dx_min, dx_max, max_ratio,
    physics, used, gpu_bytes, host_bytes (null without an estimate), error}."""
    records = []
    for mesh_spec in spec.meshes:
        mesh = meshes.get(mesh_spec.name)
        try:
            max_ratio = mesh_values(mesh_spec, parameters)['max_ratio']
        except (ValueError, KeyError):   # reported by validate
            max_ratio = None
        part = by_mesh.get(mesh_spec.name)
        records.append({
            'name': mesh_spec.name, 'kind': mesh_spec.kind, 'mode': mesh_spec.mode,
            'shape': (None if mesh is None or mesh.kind != TENSOR_MESH
                      else [mesh.nx, mesh.ny] + ([mesh.nz] if mesh.z_edges is not None else [])),
            'elements': (None if mesh is None or mesh.kind == TENSOR_MESH
                         else getattr(mesh, 'film_triangles', 0) or mesh.n_elements),
            'cells': None if mesh is None else mesh.n_cells,
            'dx_min': None if mesh is None else mesh.dx_min, 'dx_max': None if mesh is None else mesh.dx_max,
            'max_ratio': max_ratio, 'physics': [physics.name for physics in spec.physics_on(mesh_spec.name)],
            'used': mesh_spec.name in meshes or mesh_spec.name in mesh_errors,
            'gpu_bytes': None if part is None else part.gpu_steady, 'host_bytes': None if part is None else part.host,
            'error': mesh_errors.get(mesh_spec.name)})
    return records
