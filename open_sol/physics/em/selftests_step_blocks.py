"""em_fdtd_step_blocks: the gpu advance_steps graphs (runs of quiet steps replayed as one graph, fdtd_2d_base
_advance_block) must reproduce the per-step path bit for bit; registered through selftests_backend."""
import numpy as np

from ...model.schema import SelfTestCase
from ...model.spec import FeatureSpec, GeometrySpec
from .selftests_bloch import _BLOCH_AXIS, _OBLIQUE_SIZE, _PHYSICS_NAME, _TRANSMITTED_FLUX, _oblique_spec

_DURATION = 80e-15        # s: ~3500 steps of 10 nm cells, the pulse reaches the glass and the flux line
_PROBE = 'probe'
_PROBE_ALONG = 3.0e-6     # m along the propagation axis (the wave's path between interface and flux line)
_MAX_WALL_TIME = 600.0    # s per case (four short runs)
_BLOCK_STEPS_ON = 32      # fdtd_2d_base.STEP_BLOCK_STEPS of the block runs


def _block_spec(polarization):
    """Device strip of the oblique Bloch case (CPML along the propagation axis, tabled line-source pulse, line flux
    DFT) on the gpu, shortened, plus a field probe."""
    bloch_axis = _BLOCH_AXIS[polarization]
    spec = _oblique_spec(f'em_fdtd_{polarization}', 'device', bloch_axis)
    spec.study.settings['duration'] = _DURATION
    spec.solver_defaults.backend = 'gpu'
    across = 0.5 * _OBLIQUE_SIZE[1]
    x, y = (_PROBE_ALONG, across) if bloch_axis == 'y' else (across, _PROBE_ALONG)
    spec.geometry.append(GeometrySpec('probe_point', 'point', {'x': x, 'y': y}))
    spec.physics[0].features.append(FeatureSpec(_PROBE, 'field_probe', ['probe_point'], {'component': polarization}))
    return spec


def _run_outputs(spec, block_steps):
    """Run spec with fdtd_2d_base.STEP_BLOCK_STEPS = block_steps (1: per-step path) -> ({name: value} of the native
    fields, the probe and flux results and the clocks, steps run inside block graphs)."""
    from ...model.study import BuildFailed, RunControl, StudyFailed, run_study
    from .solvers import fdtd_2d_base as engine_base
    failures = []

    def emit(event):
        if isinstance(event, (BuildFailed, StudyFailed)):
            failures.append(f'{event.message}\n{event.traceback}')
    saved = engine_base.STEP_BLOCK_STEPS
    engine_base.STEP_BLOCK_STEPS = block_steps
    try:
        session = run_study(spec, emit, RunControl(live_results=False, keep_solutions=False))
    finally:
        engine_base.STEP_BLOCK_STEPS = saved
    try:
        if failures or session is None:
            raise RuntimeError(f'em_fdtd_step_blocks run (STEP_BLOCK_STEPS {block_steps}) failed: '
                               f"{failures[0] if failures else 'no session'}")
        engine = session.runner.physics[_PHYSICS_NAME].engine
        outputs = {f'{physics}.{info.name}': np.array(session.field(info.name, physics=physics, native=True).values)
                   for physics, info in session.available_fields()}
        for feature in (_PROBE, _TRANSMITTED_FLUX):
            outputs[feature] = session.feature_result(_PHYSICS_NAME, feature)
        outputs['clock'] = {'runner_t': session.runner.t, 'engine_time': float(engine.time),
                            'n_step': int(engine.n_step)}
        return outputs, int(engine.n_block_steps)
    finally:
        if session is not None:
            session.close()


def _differences(first, second, path, found):
    """Append to found the paths where first and second differ (arrays: exact, NaN equal to NaN)."""
    if isinstance(first, dict) or isinstance(second, dict):
        if not (isinstance(first, dict) and isinstance(second, dict)) or first.keys() != second.keys():
            found.append(f'{path}: keys')
            return
        for key in first:
            _differences(first[key], second[key], f'{path}.{key}', found)
        return
    if isinstance(first, (list, tuple)) and any(isinstance(item, (dict, list, tuple)) for item in first):
        if not isinstance(second, (list, tuple)) or len(first) != len(second):
            found.append(f'{path}: length')
            return
        for index, (item, other) in enumerate(zip(first, second)):
            _differences(item, other, f'{path}[{index}]', found)
        return
    if isinstance(first, str) or isinstance(second, str) or first is None or second is None:
        if first != second:
            found.append(path)
        return
    first_array, second_array = np.asarray(first), np.asarray(second)
    numeric = first_array.dtype.kind in 'biufc' and second_array.dtype.kind in 'biufc'
    if not np.array_equal(first_array, second_array, equal_nan=numeric):
        found.append(path)


def _check_step_blocks(_results_by_name):
    """Per polarisation: per-step run vs block run, every output bit-equal and the block run's graphs used."""
    details, n_different, blocks_missing = {}, 0, 0
    for polarization in ('ez', 'hz'):
        per_step, per_step_blocks = _run_outputs(_block_spec(polarization), 1)
        blocked, block_steps = _run_outputs(_block_spec(polarization), _BLOCK_STEPS_ON)
        found = []
        _differences(per_step, blocked, polarization, found)
        n_different += len(found)
        blocks_missing += int(block_steps == 0 or per_step_blocks != 0)
        details[polarization] = {'different': found[:20], 'n_different': len(found), 'n_steps':
                                 blocked['clock']['n_step'], 'block_steps': block_steps,
                                 'per_step_run_block_steps': per_step_blocks}
    error = float(n_different + blocks_missing)
    return {'measured': error, 'expected': 0.0, 'error': error, 'tolerance': 0.5, 'details': details}


STEP_BLOCK_CASE = SelfTestCase(
    name='em_fdtd_step_blocks',
    label='EM FDTD: step-block graphs vs per-step graphs',
    description=('The oblique Bloch strips of em_oblique_fresnel (E_z, Bloch kx, CPML along y) and '
                 'em_hz_brewster_oblique (H_z, Bloch ky, CPML along x), device run shortened to 80 fs, with a field '
                 'probe: both field sets and both CPML axes in the fused Yee launches, a tabled line-source pulse, the '
                 'device line DFT and the probe rows. Each runs on the gpu twice: per step (STEP_BLOCK_STEPS = 1: '
                 'the H and E graphs of advance) and through the runner hand-off with runs of quiet steps replayed '
                 'as one graph (advance_steps). Every native field, the probe series, the flux spectrum and the '
                 'clocks must be bit-equal (the same launches in the same order), and the block run must have used '
                 'block graphs. error = differing outputs + runs without blocks, tolerance 0.5.'),
    specs=lambda: {}, check=_check_step_blocks, backends=('gpu',), max_wall_time=_MAX_WALL_TIME)
