"""Profile magnetic_fields_transient_3d on the gpu: the device Newton loop (transient_device3d: element kernels on the
saturating Nedelec elements, a real cuDSS factor refreshed from device values) on a saturating steel block (19 % of the
elements) inside a sine current-driven coil, 48 x 48 x 36 mm of Kuhn tetrahedra, 5 steps to the current peak. Runs
(elements / unknowns about): 'linear_small' (7.8e3 / 1e4), 'linear' (6.2e4 / 7.5e4), 'quadratic_small' (7.8e3 / 5e4) and
'conductor' ('linear_small' with a current-driven copper bar beside the coil: a bordered operator). About 45 s by
estimate; --runs picks some of them, --warmup runs the small model first (kernel compiles, cuDSS load), --large adds
'linear_large' (2.1e5 / 2.5e5, 4.1e4 of them saturating: tangents in more than one chunk) and 'quadratic' (6.2e4 / 4e5);
several GB of cuDSS factor, minutes.
--kernels instead steps grid models of the same block on the host evaluation and on the device loop that replaces it
(one build each, same gpu backend and cuDSS) and compares them: ms per step after the first, ms of the publish of an
accepted step (host work on both routes), of one law and force evaluation, line-search trial, direction terms, tangent
operator, factorisation and solve, and the largest relative differences of force, energy, tangent and search terms on
one identical state; the four models above, with --large all six. By estimate (not measured) the device loop pays
from about 1e3 saturating elements on; the factorisation bounds the gain of a whole step on large meshes. Run from any
folder:
python profiler_solver_magnetic_transient_3d.py [--large] [--warmup] [--runs NAME ...] [--no-cprofile]
python profiler_solver_magnetic_transient_3d.py --kernels [--large]"""
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import profiler_harness  # noqa: E402
from profiler_harness import SOLVER_ROLE_PARTS, STUDY_PARTS, main  # noqa: E402

SIZE = (48.0, 48.0, 36.0)                    # mm, window
# mm, (low, high) corners on the 4 mm grid of the small meshes
CORE = ((12.0, 12.0, 4.0), (36.0, 36.0, 32.0))
COIL_OUTER, COIL_INNER = ((4.0, 4.0, 8.0), (44.0, 44.0, 28.0)), ((12.0, 12.0, 8.0), (36.0, 36.0, 28.0))
BAR = ((0.0, 44.0, 12.0), (48.0, 48.0, 24.0))
TIME_STEP, N_STEPS, FREQUENCY = 1e-3, 5, 50.0   # s, steps to the current peak, Hz
TURNS, CURRENT = 200, 60.0                   # turns, A: the block passes J_s
BAR_CURRENT = 100.0                          # A
STEEL_MU, STEEL_POLARIZATION, STEEL_SIGMA = 1000.0, 1.0, 1e5   # initial mu_dc, J_s [T], S/m
COPPER_SIGMA = 5.8e7                         # S/m
SMALL, FINE, FINEST = 4.0, 2.0, 4.0 / 3.0     # mm, edges of the Kuhn cubes (whole fractions of the 4 mm grid)
# run: (discretization, cube edge [mm], with the bar)
MODELS = {'linear_small': ('linear', SMALL, False), 'linear': ('linear', FINE, False),
          'quadratic_small': ('quadratic', SMALL, False), 'conductor': ('linear', SMALL, True)}
# linear_large: 4.1e4 saturating elements, more than one NONLINEAR_CHUNK (2e4) of the solver; no self-test has that
LARGE_MODELS = {'linear_large': ('linear', FINEST, False), 'quadratic': ('quadratic', FINE, False)}
KERNEL_REPEATS = 5                           # timed calls per phase (one more is discarded)


def _models(large):
    return {**MODELS, **(LARGE_MODELS if large else {})}


def _model_spec(order, cell, with_bar):
    """ModelSpec of one run (Automatic 'linear' solver: double cuDSS on the gpu backend)."""
    from open_sol.model.spec import FeatureSpec, GeometrySpec, MaterialSpec
    from open_sol.physics.magnetic.selftests_3d import _box
    from open_sol.physics.magnetic.selftests_transient3d import _spec

    def box(name, corners):
        return _box(name, *(tuple(1e-3 * value for value in corner) for corner in corners))
    geometry = [box('coil_outer', COIL_OUTER), box('coil_inner', COIL_INNER), box('core', CORE),
                GeometrySpec('winding', 'difference', {'base': 'coil_outer', 'subtract': ['coil_inner']})]
    drive = {'drive': 'current', 'waveform': 'sine', 'frequency': FREQUENCY, 'phase': 0.0}
    features = [FeatureSpec('coil', 'coil', ['winding'], {'axis': 'z', 'turns': TURNS, 'current': CURRENT, **drive})]
    materials = [MaterialSpec('steel', properties={'mu_dc': STEEL_MU, 'saturation_polarization': STEEL_POLARIZATION,
                                                   'sigma_dc': STEEL_SIGMA}, selection=['core'])]
    if with_bar:
        geometry.append(box('bar', BAR))
        materials.append(MaterialSpec('copper', properties={'sigma_dc': COPPER_SIGMA}, selection=['bar']))
        features.append(FeatureSpec('bar', 'solid_conductor', ['bar'],
                                    {'plus_face': 'x_lo', 'minus_face': 'x_hi', 'current': BAR_CURRENT, **drive}))
    return _spec(f'3D transient magnetics: saturating block in a coil ({order}, {cell:g} mm'
                 f"{', solid conductor' if with_bar else ''})", tuple(1e-3 * length for length in SIZE), features,
                 1e-3 * cell, materials, geometry,
                 {'time_step': TIME_STEP, 'time_scheme': 'bdf2', 'discretization': order}, N_STEPS * TIME_STEP,
                 backend='gpu')


def _specs(large):
    return {run: _model_spec(*model) for run, model in _models(large).items()}


def _warmup_specs():
    """{run: ModelSpec} of --warmup: the small linear model (cuDSS load, degree-1 kernels)."""
    return {'linear_small': _model_spec(*MODELS['linear_small'])}


PHYSICS = 'open_sol.physics.magnetic.solver_transient_fem3d:MagneticTransientFEMPhysics3D'
NEWTON = 'open_sol.physics.magnetic.transient_device3d:Transient3DDeviceNewton'
PARTS = STUDY_PARTS + SOLVER_ROLE_PARTS + tuple((f'{NEWTON}.{method}', f'device Newton: {label}') for method, label in (
    ('__init__', '__init__ (patterns, uploads)'), ('load_materials', 'load_materials'),
    ('solve_step', 'solve_step (the loop)'), ('begin_step', 'begin_step (uploads, start evaluation)'),
    ('evaluate', 'evaluate (law, force, residual)'), ('tangent', 'tangent (blocks, operator values)'),
    ('factorize', 'factorize'), ('solution', 'solution (right-hand side, solve, ports)'),
    ('direction_terms', 'direction_terms (flux peak, search terms)'),
    ('_line_search', '_line_search (halvings)'),
)) + tuple((f'{PHYSICS}.{method}', f'physics: {method}') for method in (
    'prepare', 'finalize', 'step', '_build', '_advance', '_newton', '_nonlinear_terms', '_flux_peak',
    '_tangent_operator', '_solve_system', '_finish_step', '_publish', '_bookkeeping',
)) + (('open_sol.fem.fixed_pattern:DevicePatternCsr.__init__', 'fixed pattern: DevicePatternCsr.__init__'),)


# ---- --kernels: the device loop against the host evaluation on identical models ----
def _grid_physics(order, cell, with_bar, on_device):
    """MagneticTransientFEMPhysics3D of a run's model without the model layer, built; on_device False: the host
    evaluation on the same cuDSS back end."""
    import numpy as np
    from open_sol.physics.magnetic.selftests_transient3d_device import _assign, _box_physics
    physics, cells = _box_physics([np.arange(int(round(length / cell)) + 1) * cell for length in SIZE], order,
                                  time_step=TIME_STEP)

    def inside(corners):
        low, high = (np.asarray(corner) / cell for corner in corners)
        return ((cells >= low) & (cells < high)).all(axis=1)
    winding = inside(COIL_OUTER) & ~inside(COIL_INNER)
    _assign(physics, inside(CORE), STEEL_MU, STEEL_SIGMA, STEEL_POLARIZATION)
    physics.add_coil('coil', winding, 'z', TURNS, amplitude=CURRENT, waveform='sine', frequency=FREQUENCY)
    if with_bar:
        _assign(physics, inside(BAR), sigma=COPPER_SIGMA)
        physics.add_solid_conductor('bar', inside(BAR), drive='current', amplitude=BAR_CURRENT, waveform='sine',
                                    frequency=FREQUENCY)
    physics._device_newton_allowed = on_device
    physics.finalize()
    return physics


def _milliseconds(call):
    """Median ms of call() between device synchronisations, the first call dropped."""
    import cupy as cp
    seconds = []
    for _ in range(KERNEL_REPEATS + 1):
        cp.cuda.Device().synchronize()
        start = time.perf_counter()
        call()
        cp.cuda.Device().synchronize()
        seconds.append(time.perf_counter() - start)
    return 1e3 * statistics.median(seconds[1:])


def _stepped(physics):
    """(ms per step after the first, ms of them in _finish_step, Newton iterations of the timed steps, cuDSS / host
    factorisations of the timed steps)."""
    import cupy as cp
    physics.step(0.0, TIME_STEP)   # compiles, plans
    finish, published = physics._finish_step, []

    def timed_finish(*args):
        cp.cuda.Device().synchronize()
        start = time.perf_counter()
        finish(*args)
        cp.cuda.Device().synchronize()
        published.append(time.perf_counter() - start)
    physics._finish_step = timed_finish
    iterations = physics.work_counters()['newton_iterations']
    factorizations = physics.host_solver.n_factorizations
    cp.cuda.Device().synchronize()
    start = time.perf_counter()
    for step in range(1, N_STEPS):
        physics.step(step * TIME_STEP, TIME_STEP)
    cp.cuda.Device().synchronize()
    seconds = time.perf_counter() - start
    del physics._finish_step   # the class's method again
    return (1e3 * seconds / (N_STEPS - 1), 1e3 * statistics.mean(published),
            physics.work_counters()['newton_iterations'] - iterations,
            physics.host_solver.n_factorizations - factorizations)


def _host_phases(physics, state, load, scale) -> list:
    """[(phase, ms)] of the host evaluation at the unknowns `state`."""
    import numpy as np
    values = physics._full(state)
    constant_data, constant = physics._constant_operator(scale)
    tangents = physics._nonlinear_terms(values, tangents=True)[2]
    matrix = physics._tangent_operator(constant_data, tangents, scale)
    factor = physics._factor
    border = np.zeros(len(physics._bordered))

    def evaluate():
        force = physics._nonlinear_terms(values, tangents=True)[0]
        internal = np.concatenate((force[physics._free], border))
        return np.abs(internal + constant @ state - load).max(), np.abs(load).max(), np.abs(internal).max()

    def trial():
        product = constant @ state   # the search direction's
        return physics._nonlinear_terms(values, forces=False)[1] + 0.5 * float(state @ product)

    def factorize():
        physics._operator_revision += 1
        factor.factorize(matrix, physics._operator_revision)
    return [('law, force and residual', _milliseconds(evaluate)),
            ('line-search trial (energy)', _milliseconds(trial)),
            ('flux peak of the direction', _milliseconds(lambda: physics._flux_peak(values))),
            ('tangent operator', _milliseconds(lambda: physics._tangent_operator(constant_data, tangents, scale))),
            ('factorisation', _milliseconds(factorize)),
            ('solve', _milliseconds(lambda: factor.factorization.solve_host(load)))]


def _device_phases(physics, state, load, scale) -> list:
    """[ms] of the device loop's phases in _host_phases' order, each with its host read where the loop has one."""
    import cupy as cp
    newton = physics._newton_device
    current = newton.begin_step(state, load, scale)
    trial = newton._iterates[1]
    newton._direction[...] = 1e-3 * current.state
    right_side = cp.asarray(load)

    def evaluate():
        newton.evaluate(current, newton._start_terms)
        return cp.asnumpy(newton._start_terms)

    def halving():
        newton._move(trial, current, 0.5)
        return newton.energy(trial)
    newton.tangent(current)
    return [_milliseconds(call) for call in (
        evaluate, halving, lambda: newton.direction_terms(current), lambda: newton.tangent(current), newton.factorize,
        lambda: newton._device_solve(right_side))]


def _print_row(name, host, device):
    print(f'  {name:<34}{host:>12.3f}{device:>12.3f}{host / device:>9.1f}x', flush=True)


def _compare_model(label, order, cell, with_bar):
    """Print one model's step and phase times on both routes and the differences on identical input."""
    import numpy as np
    from open_sol.physics.magnetic.selftests_transient3d_device import evaluation_differences
    host = _grid_physics(order, cell, with_bar, False)
    host_step, host_publish, host_iterations, host_factorizations = _stepped(host)
    scale = host._step_context[0]
    state = np.concatenate((host.values[host._free], [conductor.voltage / scale for conductor in host._bordered]))
    force = host._nonlinear_terms(host.values)[0]
    load = float(np.abs(force).max()) * np.sin(1.0 + np.arange(state.size))
    phases = _host_phases(host, state, load, scale)
    host._factor.drop()   # one factor at a time on the device
    device = _grid_physics(order, cell, with_bar, True)
    device_step, device_publish, device_iterations, device_factorizations = _stepped(device)
    if device._newton_device is None:
        raise RuntimeError(f'{label}: the device Newton loop did not run (cuDSS missing or refused)')
    print(f'\n{label}: {host.elements.size} elements ({host._nonlinear.size} saturating), {state.size} unknowns, '
          f'degree {host.order}; Newton iterations / factorisations of the {N_STEPS - 1} timed steps: host '
          f'{host_iterations} / {host_factorizations}, device {device_iterations} / {device_factorizations}\n'
          f"  {'ms':<34}{'host':>12}{'device':>12}{'ratio':>10}")
    _print_row('one step', host_step, device_step)
    _print_row('publish (host on both routes)', host_publish, device_publish)
    for (name, host_ms), device_ms in zip(phases, _device_phases(device, state, load, scale)):
        _print_row(name, host_ms, device_ms)
    flux, expected = (np.stack([physics._element_values[f'B_{axis}'] for axis in 'xyz']) for physics in (device, host))
    print(f'  element B after {N_STEPS} steps, largest relative difference: '
          f'{np.abs(flux - expected).max() / np.abs(expected).max():.2e}')
    device._drop_device_newton()
    differences = evaluation_differences(device, state, scale)
    print('  identical input, largest relative differences: '
          + ', '.join(f'{name} {error:.1e}' for name, error in differences.items()), flush=True)


def compare_kernels(large):
    """--kernels: every model on both routes."""
    for label, model in _models(large).items():
        _compare_model(label, *model)


def _pop_flag(flag):
    """Whether `flag` was given (removed from sys.argv: the harness parser never sees it)."""
    given = flag in sys.argv
    if given:
        sys.argv.remove(flag)
    return given


if __name__ == '__main__':
    with_large = _pop_flag('--large')
    if '--kernels' in sys.argv[1:] and not profiler_harness.CHECK_ONLY:
        compare_kernels(with_large)
    else:
        main('magnetic_transient_3d' + ('_large' if with_large else ''), PARTS, __doc__, case=None,
             specs=lambda: _specs(with_large), warmup_specs=_warmup_specs)
