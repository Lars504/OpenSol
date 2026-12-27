"""Profile magnetic_fields_transient on the gpu: the device Newton loop (transient_device: element kernels, a real cuDSS
factor refreshed from device values) on the frame-core inductor of the example hysteretic_core_inductor_transient.json.
Runs (P1 triangles of an 80 mm window; elements / dofs about): 'saturating_small' (3e3 / 2e3), 'saturating_medium' (3e4
/ 1.6e4) and 'saturating_large' (2e5 / 1e5), a saturation_polarization core on current-driven coils, 10 steps; and
'hysteretic_circuit' (the example at its own size, 1.3e4 / 6.5e3, Jiles-Atherton core and external circuit, half a
period = 50 steps: the hysteretic law stays on the host). About 40 s by estimate; --runs picks some of them, --warmup
runs the small model first (kernel compiles, cuDSS load).
--kernels instead steps grid models of the same core on the device loop and on the host evaluation it replaces
(one build each, same gpu backend and cuDSS) and compares them: ms per step after the first, ms of one evaluation /
tangent and operator values / factorisation / solve / residual norm, and the largest relative differences of force,
tangent and fields at the reached A; sizes 3.2e3 and 3e4 elements planar, 3e4 axisymmetric (6 rule points), 1.3e4
hysteretic, with --large 2e5 planar. Run from any folder:
python profiler_solver_magnetic_transient.py [--warmup] [--runs NAME ...] [--no-cprofile]
python profiler_solver_magnetic_transient.py --kernels [--large]"""
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import profiler_harness  # noqa: E402
from profiler_harness import REPOSITORY, SOLVER_ROLE_PARTS, STUDY_PARTS, main  # noqa: E402

EXAMPLE = REPOSITORY / 'examples' / 'magnetic' / 'hysteretic_core_inductor_transient.json'
WINDOW = 80e-3                               # m
CELLS = {'saturating_small': 2e-3, 'saturating_medium': 0.65e-3, 'saturating_large': 0.253e-3}   # m, triangle size
TIME_STEP, N_STEPS = 5e-4, 10                # s, a quarter period of the 50 Hz drive
CURRENT, FREQUENCY, TURNS = 20.0, 50.0, 100  # A, Hz, turns: about 16 kA/m in the core at the peak
STEEL = {'mu_dc': 1000.0, 'saturation_polarization': 2.0, 'sigma_dc': 1e5}   # J_s [T], S/m
HYSTERETIC_STEEL = {'ja_ms': 1.6e6, 'ja_a': 1100.0, 'ja_k': 400.0, 'ja_c': 0.2, 'ja_alpha': 1.6e-3}
# --kernels: (label, cells per axis, axisymmetric, hysteretic core); 2 cells^2 elements
GRID_MODELS = (('planar 3.2e3', 40, False, False), ('planar 3e4', 122, False, False),
               ('axisymmetric 3e4', 122, True, False), ('hysteretic 1.3e4', 80, False, True))
LARGE_GRID_MODEL = ('planar 2e5', 316, False, False)
KERNEL_STEPS, KERNEL_REPEATS = 6, 7          # steps (the first one compiles and plans), calls per timed phase


def _saturating_spec(cell):
    """The example with a saturating core, sine current-driven coils instead of the circuit and triangles of `cell`."""
    from open_sol.io.model_io import load_model
    spec = load_model(EXAMPLE)
    physics = spec.physics[0]
    physics.features = [feature for feature in physics.features if feature.type in ('coil', 'bh_loop')]
    for feature in physics.features:
        if feature.type == 'coil':
            feature.params.update(drive='current', current=CURRENT, waveform='sine', frequency=FREQUENCY)
    physics.settings['time_step'] = TIME_STEP
    for material in spec.materials:
        if material.name == 'steel':
            material.properties = dict(STEEL)
    spec.meshes[0].dx = cell
    spec.study.settings['duration'] = N_STEPS * TIME_STEP
    spec.derived_values = []
    spec.solver_defaults.backend = 'gpu'
    return spec


def _hysteretic_spec():
    """The example itself (size, steps per period, circuit) for half a period on the gpu backend."""
    from open_sol.io.model_io import load_model
    spec = load_model(EXAMPLE)
    spec.study.settings['duration'] = '0.5/f_drive'
    spec.derived_values = []
    spec.solver_defaults.backend = 'gpu'
    return spec


def _specs():
    return {**{run: _saturating_spec(cell) for run, cell in CELLS.items()}, 'hysteretic_circuit': _hysteretic_spec()}


def _warmup_specs():
    """{run: ModelSpec} of --warmup: the small saturating model (cuDSS load, planar kernels)."""
    return {'saturating_small': _saturating_spec(CELLS['saturating_small'])}


PHYSICS = 'open_sol.physics.magnetic.solver_transient_fem:MagneticTransientFEMPhysics'
NEWTON = 'open_sol.physics.magnetic.transient_device:TransientDeviceNewton'
PARTS = STUDY_PARTS + SOLVER_ROLE_PARTS + tuple((f'{NEWTON}.{method}', f'device Newton: {label}') for method, label in (
    ('__init__', '__init__ (patterns, uploads)'), ('load_materials', 'load_materials'),
    ('solve_field', 'solve_field (the loop)'), ('evaluate', 'evaluate (law, force)'),
    ('_host_law_terms', '_host_law_terms (Jiles-Atherton, magnets)'), ('tangent', 'tangent (blocks, data)'),
    ('factorize', 'factorize (operator values, factor)'), ('_solve', '_solve (circuit included)'),
    ('_norm_terms', '_norm_terms (step limit)'), ('_turn_band', '_turn_band'),
    ('publish', 'publish (fields of the accepted step, transfer)'), ('_accepted', '_accepted (A, transfer)'),
)) + tuple((f'{PHYSICS}.{method}', f'physics: {method}') for method in (
    'prepare', 'finalize', 'step', '_build_linear', '_advance', '_solve_field', '_solve_motion', '_constitutive',
    '_tangent_matrix', '_system_operator', '_residual_norm', '_finish_step', '_commit_magnets',
)) + (
    ('open_sol.physics.magnetic.hysteresis:JilesAtherton.evaluate', 'hysteresis: JilesAtherton.evaluate'),
    ('open_sol.core.circuit:FieldCircuit.solve_transient', 'circuit: solve_transient'),
    ('open_sol.fem.fixed_pattern:DevicePatternCsr.__init__', 'fixed pattern: DevicePatternCsr.__init__'),
)


# ---- --kernels: the device loop against the host evaluation on identical models ----
def _grid_physics(cells, axisymmetric, hysteretic, on_device):
    """MagneticTransientFEMPhysics of the frame core on cells x cells squares split in two (no model layer), built;
    on_device False: the host evaluation on the same cuDSS back end."""
    import numpy as np
    from open_sol.fem.domain import TriangleDomain
    from open_sol.fem.mesh import build_triangle_mesh
    from open_sol.physics.magnetic.solver_transient_fem import MagneticTransientFEMPhysics
    from open_sol.solvers.sparse_direct import SparseDirectSolver
    ticks = np.linspace(0.0, WINDOW, cells + 1)
    x, y = np.meshgrid(ticks, ticks)
    corner = (np.arange(cells)[:, None] * (cells + 1) + np.arange(cells)).ravel()
    triangles = np.concatenate([np.column_stack([corner, corner + 1, corner + cells + 2]),
                                np.column_stack([corner, corner + cells + 2, corner + cells + 1])])
    mesh = build_triangle_mesh(np.column_stack([x.ravel(), y.ravel()]), triangles, window=(0.0, 0.0, WINDOW, WINDOW))
    domain = TriangleDomain(mesh, backend='gpu')
    physics = MagneticTransientFEMPhysics(domain, TIME_STEP, thickness=20e-3, axisymmetric=axisymmetric,
                                          nonlinear_max_iterations=100,
                                          host_solver=SparseDirectSolver('cudss', backend='gpu'))
    points = 1e3 * domain.host_centroids(clamp_to_physical=False)   # mm

    def box(x0, y0, x1, y1):
        return (points[:, 0] > x0) & (points[:, 0] < x1) & (points[:, 1] > y0) & (points[:, 1] < y1)
    core = box(20, 20, 60, 60) & ~box(30, 30, 50, 50)
    steel = HYSTERETIC_STEEL if hysteretic else {
        'mu_dc_xx': STEEL['mu_dc'], 'mu_dc_yy': STEEL['mu_dc'], 'sigma_dc_xx': STEEL['sigma_dc'],
        'sigma_dc_yy': STEEL['sigma_dc'], 'saturation_polarization': STEEL['saturation_polarization']}
    materials = domain.materials
    materials.add_properties(dict.fromkeys([name for name in steel if not name.endswith(('_xx', '_yy'))], 0.0))
    for name, value in steel.items():
        materials.assign(name, core, value)
    coils = {'go': (box(31, 32, 37, 48), '+z'), 'ret': (box(13, 32, 19, 48), '-z')}
    for name, (mask, direction) in coils.items():
        for axis in ('xx', 'yy'):
            materials.assign(f'sigma_dc_{axis}', mask, 5.8e7)
        physics.add_coil(name, mask, turns=TURNS, direction=direction, current=CURRENT, waveform='sine',
                         frequency=FREQUENCY)
    physics._device_newton_allowed = on_device
    physics.finalize()
    return physics


def _milliseconds(call, repeats=KERNEL_REPEATS):
    """Median ms of call() between device synchronisations, the first call dropped."""
    import cupy as cp
    seconds = []
    for _ in range(repeats + 1):
        cp.cuda.Device().synchronize()
        start = time.perf_counter()
        call()
        cp.cuda.Device().synchronize()
        seconds.append(time.perf_counter() - start)
    return 1e3 * statistics.median(seconds[1:])


def _stepped(physics):
    """(ms per step after the first, Newton iterations of the timed steps)."""
    import cupy as cp
    physics.step(0.0, TIME_STEP)   # compiles, plans
    iterations = physics.work_counters()['newton_iterations']
    cp.cuda.Device().synchronize()
    start = time.perf_counter()
    for step in range(1, KERNEL_STEPS):
        physics.step(step * TIME_STEP, TIME_STEP)
    cp.cuda.Device().synchronize()
    seconds = time.perf_counter() - start
    return 1e3 * seconds / (KERNEL_STEPS - 1), physics.work_counters()['newton_iterations'] - iterations


def _print_row(name, host, device):
    print(f'  {name:<34}{host:>12.3f}{device:>12.3f}{host / device:>9.1f}x', flush=True)


def _compare_model(label, cells, axisymmetric, hysteretic):
    """Print one model's step and phase times on both routes and the differences on identical input."""
    import cupy as cp
    import numpy as np
    from open_sol.physics.magnetic.selftests_transient_device import evaluation_differences
    host, device = (_grid_physics(cells, axisymmetric, hysteretic, on_device) for on_device in (False, True))
    host_step, host_iterations = _stepped(host)
    device_step, device_iterations = _stepped(device)
    newton = device._newton_device
    if newton is None:
        raise RuntimeError(f'{label}: the device Newton loop did not run (cuDSS missing or refused)')
    print(f'\n{label}: {host.elements.size} elements, {host._free.size} dofs, {newton.points} rule point(s); Newton '
          f'iterations of the timed steps: host {host_iterations}, device {device_iterations}\n'
          f"  {'ms':<34}{'host':>12}{'device':>12}{'ratio':>10}")
    _print_row('one step', host_step, device_step)
    values, scale, border = device.values.copy(), 1.0 / TIME_STEP, np.zeros(0)
    evaluation = host._constitutive(values)
    operator = host._tangent_matrix(evaluation, scale)
    device_values, device_border = cp.asarray(values), cp.zeros(0)
    state = newton.evaluate(device_values, device_border, scale)
    data = newton.tangent(state, scale)
    zero = np.zeros(values.size)
    device_zero = cp.zeros(values.size)
    rhs = evaluation.force[host._free]
    device_rhs = cp.asarray(rhs)
    revision = [host._operator_revision]

    def host_factor():
        revision[0] += 1
        host._factor.factorize(host._free_block(operator, scale), revision[0])
    phases = (
        ('law, force', lambda: host._constitutive(values),
         lambda: newton.evaluate(device_values, device_border, scale)),
        ('tangent on the fixed pattern', lambda: host._tangent_matrix(evaluation, scale),
         lambda: newton.tangent(state, scale)),
        ('free block and factorisation', host_factor, lambda: newton.factorize(data, scale)),
        ('solve', lambda: host._factor.factorization.solve_host(rhs),
         lambda: newton._solve(device_rhs, 0.0, TIME_STEP)),
        ('residual norm', lambda: host._residual_norm(evaluation, values, border, scale, zero, zero, border, None),
         lambda: cp.asnumpy(newton._norm_terms(state, device_zero, scale))),
        ('published fields', lambda: host._constitutive(values), lambda: newton.publish(state)))
    for name, host_call, device_call in phases:
        _print_row(name, _milliseconds(host_call), _milliseconds(device_call))
    print(f'  A after {KERNEL_STEPS} steps, largest relative difference: '
          f'{np.abs(device.values - host.values).max() / np.abs(host.values).max():.2e}')
    differences = evaluation_differences(device, values, border, scale)
    print('  identical input, largest relative differences: '
          + ', '.join(f'{name} {error:.1e}' for name, error in differences.items()), flush=True)
    device._drop_device_newton()
    host._factor.drop()


def compare_kernels(large):
    """--kernels: every grid model on both routes."""
    for model in GRID_MODELS + ((LARGE_GRID_MODEL,) if large else ()):
        _compare_model(*model)


if __name__ == '__main__':
    if '--kernels' in sys.argv[1:] and not profiler_harness.CHECK_ONLY:
        compare_kernels('--large' in sys.argv[1:])
    else:
        main('magnetic_transient', PARTS, __doc__, case=None, specs=_specs, warmup_specs=_warmup_specs)
