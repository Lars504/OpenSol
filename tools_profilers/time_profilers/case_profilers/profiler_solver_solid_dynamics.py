"""Profile the linear structural dynamics of the FEM solids (solid_mechanics_3d on tetrahedra, solid_mechanics on
triangles; P2, cuDSS 'linear' node) on the gpu: the device steps of structural_dynamics_device.py. Runs (free unknowns
about; clamped slabs under a traction that follows t, dt 50 ns): 'tetrahedra_small' (1.7e3), 'tetrahedra' (2.8e4, a
displacement probe), 'tetrahedra_stress' (the same with a von Mises probe), 'triangles' (8e4) and 'triangles_damped'
(Rayleigh damping, generalized_alpha), 200 steps each; about 50 s by estimate. --large runs 'tetrahedra_large' (2.5e5
unknowns, von Mises probe, 100 steps, some GB of factor) instead. --host: the same runs on the previous route (host
steps on the same cuDSS factor, whole-mesh stress probes) for the comparison of whole runs. --warmup runs the small
model first (cuDSS load, kernel compiles).

--kernels instead steps structured models without the model layer on both routes from the same initial state (tetrahedra
of about 1.7e3 and 2.8e4 unknowns, the second also with a stress probe, triangles of 8e4 undamped and damped; with
--large tetrahedra of 2.5e5) and prints ms per step after the first (probe records included), ms of the load at a new t,
the two matrix products and one solve (host: with its transfers), of the stress probe by its element patch against the
whole-mesh pass, and the largest relative differences of u, v, a, reactions, energies and probe series. Estimate, not a
measurement: the device steps should start to pay above about 5e3 unknowns, where the host products and transfers
outweigh the launches; the patch probe at every size. Run from any folder:
python profiler_solver_solid_dynamics.py [--large] [--host] [--warmup] [--runs NAME ...] [--no-cprofile]
python profiler_solver_solid_dynamics.py --kernels [--large]"""
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import profiler_harness  # noqa: E402
from profiler_harness import SOLVER_ROLE_PARTS, STUDY_PARTS, main  # noqa: E402

MILLIMETRE = 1e-3
TIME_STEP, N_STEPS, N_LARGE_STEPS = 5e-8, 200, 100   # s
TRACTION, ANGULAR = 1e7, 6e5                         # Pa, rad/s: about 2 periods in N_STEPS
DAMPING = {'time_integration': 'generalized_alpha', 'rho_infinity': 0.8, 'rayleigh_alpha': 1e4, 'rayleigh_beta': 1e-9}
# --kernels: (label, dimension, cells per axis, stress probe, damped)
SMALL_MODEL = ('tetrahedra 1.7e3, stress probe', 3, (6, 4, 2), True, False)
KERNEL_MODELS = (SMALL_MODEL, ('tetrahedra 2.8e4, u probe', 3, (20, 10, 5), False, False),
                 ('tetrahedra 2.8e4, stress probe', 3, (20, 10, 5), True, False),
                 ('triangles 8e4, stress probe', 2, (140, 72), True, False),
                 ('triangles 8e4, damped', 2, (140, 72), True, True))
LARGE_KERNEL_MODEL = ('tetrahedra 2.5e5, stress probe', 3, (40, 20, 12), True, False)
KERNEL_STEPS, LARGE_KERNEL_STEPS, KERNEL_REPEATS = 100, 30, 5


def _on_cudss(spec):
    """spec with its solid's 'linear' role on a cuDSS node (the device steps need one)."""
    from open_sol.model.spec import SolverSpec
    spec.solvers.append(SolverSpec('factor', 'sparse_direct', {'back_end': 'cudss'}))
    spec.physics[0].solvers['linear'] = 'factor'
    return spec


def _slab(title, size, cell, component, steps, settings=None):
    """A steel slab of `size` [mm] clamped on x_lo, pulled along its last axis on x_hi by a sine of t, probed near the
    middle."""
    from open_sol.model.spec import FeatureSpec
    from open_sol.physics.mechanics.selftests_dynamics import _probe, _spec_2d, _spec_3d, _transient
    size = tuple(MILLIMETRE * edge for edge in size)
    axes = 'xyz'[:len(size)]
    traction = {f't_{axis}': 0.0 for axis in axes}
    traction[f't_{axes[-1]}'] = f'{TRACTION!r}*sin({ANGULAR!r}*t)'
    features = [FeatureSpec('clamp', 'fixed', ['x_lo']), FeatureSpec('pull', 'boundary_load', ['x_hi'], traction),
                _probe(component)]
    build = _spec_3d if len(size) == 3 else _spec_2d
    return _on_cudss(build(title, size, {'time_integration': 'newmark', 'time_step': TIME_STEP, **(settings or {})},
                           features, MILLIMETRE * cell, _transient(steps * TIME_STEP),
                           tuple(0.52 * edge for edge in size)))


def _small():
    return _slab('dynamic slab, small', (3.0, 2.0, 1.0), 0.5, 'von_mises', N_STEPS)


def _specs():
    block, strip = (10.0, 5.0, 2.5), (10.0, 4.0)
    return {'tetrahedra_small': _small(), 'tetrahedra': _slab('dynamic slab', block, 0.5, 'u_z', N_STEPS),
            'tetrahedra_stress': _slab('dynamic slab, stress probe', block, 0.5, 'von_mises', N_STEPS),
            'triangles': _slab('dynamic strip', strip, 0.07, 'u_y', N_STEPS),
            'triangles_damped': _slab('dynamic strip, damped', strip, 0.07, 'u_y', N_STEPS, DAMPING)}


def _large_specs():
    return {'tetrahedra_large': _slab('dynamic slab, large', (10.0, 5.0, 3.0), 0.25, 'von_mises', N_LARGE_STEPS)}


def _warmup_specs():
    return {'tetrahedra_small': _small()}


MECHANICS = 'open_sol.physics.mechanics'
DYNAMICS = f'{MECHANICS}.structural_dynamics'
SOLIDS = (('2D', f'{MECHANICS}.solver_fem:SolidMechanicsFEMPhysics'),
          ('3D', f'{MECHANICS}.solver_fem3d:SolidMechanicsFEMPhysics3D'))
PARTS = STUDY_PARTS + SOLVER_ROLE_PARTS + tuple(
    (f'{solid}.{method}', f'physics {name}: {method}') for name, solid in SOLIDS for method in (
        'prepare', 'finalize', 'step', '_assemble', '_total_load')
) + tuple((f'{DYNAMICS}:DynamicSolid.{method}', f'dynamics: {method}') for method in (
    '_start_dynamics', '_build_dynamic_operators', '_follow_time', '_device_step_inputs', '_unit_load',
    '_publish_dynamic', '_append_probe_row', '_flush_probe_rows', '_record_probes', '_ensure_outputs', '_rate_nodal',
)) + tuple((f'{DYNAMICS}:LinearDynamics.{method}', f'host steps: {method}') for method in (
    'set_operators', 'start', 'step', '_jacobian_factor', 'energies',
)) + tuple((f'{DYNAMICS}_device:DeviceLinearDynamics.{method}', f'device steps: {method}') for method in (
    'set_operators', 'start', 'step', 'set_load_columns', '_end_load', 'check_finite', 'energies',
)) + (
    (f'{DYNAMICS}_device:ProbeRowTable.take', 'device steps: ProbeRowTable.take (transfer)'),
    (f'{MECHANICS}.solver_common:FEMSolidCommon._patched_probe_values', 'probes: _patched_probe_values (patch)'),
    (f'{MECHANICS}.solver_common:FEMSolidCommon._ensure_outputs', 'outputs: _ensure_outputs (whole mesh)'),
)


# ---- --kernels: both routes on identical models, without the model layer ----
def _physics(dimension, cells, stress_probe, damped):
    """(physics, probes, support mask) of a two-material 1 mm box of `cells`, kicked, under a traction and a held
    displacement of t (the drive of the device self-tests)."""
    import numpy as np
    from open_sol.fem.domain import TriangleDomain
    from open_sol.fem.domain3d import TetrahedronDomain
    from open_sol.fem.mesh3d import structured_box_mesh
    from open_sol.fem.selftests_harmonic import _rectangle_mesh
    from open_sol.physics.mechanics.selftests_dynamics_device import _drive, _set_materials
    from open_sol.physics.mechanics.solver_fem import SolidMechanicsFEMPhysics
    from open_sol.physics.mechanics.solver_fem3d import SolidMechanicsFEMPhysics3D
    from open_sol.physics.mechanics.structural_dynamics import DynamicsSettings
    from open_sol.solvers.sparse_direct import SparseDirectSolver
    size = tuple(MILLIMETRE * count / cells[0] for count in cells)   # cubes / squares
    edges = [np.linspace(0.0, length, count + 1) for length, count in zip(size, cells)]
    damping = {name: value for name, value in DAMPING.items() if name != 'time_integration'} if damped else {}
    settings = {'linear_solver': SparseDirectSolver('cudss', backend='gpu'),
                'dynamics': DynamicsSettings('generalized_alpha' if damped else 'newmark', _kernel_step(), **damping)}
    if dimension == 3:
        mesh = structured_box_mesh(*edges)
        physics = SolidMechanicsFEMPhysics3D(TetrahedronDomain(mesh, backend='gpu'), order=2, **settings)
        support, moved = physics.hold_face('x_lo', 0.0, None, 0.0), physics.hold_face('y_lo', None, 0.0, None)
    else:
        mesh = _rectangle_mesh(*edges)
        physics = SolidMechanicsFEMPhysics(TriangleDomain(mesh, backend='gpu'), discretization='quadratic', **settings)
        support, moved = physics.hold_face('x_lo', 0.0, None), physics.hold_face('y_lo', None, 0.0)
    everywhere = np.ones(mesh.n_elements, dtype=bool)
    _set_materials(physics.domain, mesh.centroids()[:, 0] > 0.5 * size[0], False)
    _drive(physics, moved, 'xyz'[:dimension])
    kick = (None,) * (dimension - 1) + (lambda points: 1e3 * points[:, 0],)
    physics.add_initial_values(everywhere, (None,) * dimension, kick)
    node = int(np.argmin(np.sum((mesh.points - 0.5 * np.array(size)) ** 2, axis=1)))
    components = ('u_abs', 'von_mises', 'stress_xx') if stress_probe else ('u_abs',)
    if dimension == 3:
        probes = [physics.add_probe_at(mesh.points[node], name) for name in components]
    else:
        probes = [physics.add_node_probe(node, name) for name in components]
    return physics, probes, support


def _kernel_step():
    from open_sol.physics.mechanics.selftests_dynamics_device import _DT
    return _DT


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


def _shown_probes(physics, probes, patched):
    """The probe values of the shown state by element patch or by the whole-mesh pass, outputs pending before."""
    physics._probe_patches = patched
    physics._write_outputs()
    physics._record_probes(physics._integrator.time, True)
    return [float(probe.get_data()[1][-1]) for probe in probes]


def _phases(physics, on_device) -> dict:
    """{phase: ms} of the parts of a step on the route's own state (after the timed steps: they leave it changed)."""
    import cupy as cp
    import numpy as np
    integrator = physics._integrator
    operators, factor = integrator.operators, integrator._jacobian_factor(_kernel_step())
    vector = np.random.default_rng(5).random(operators.n)
    if not on_device:
        rhs = vector[operators.free]
        return {'load at a new t': _milliseconds(physics._total_load),
                'products M x, K x': _milliseconds(lambda: (operators.mass @ vector, operators.stiffness @ vector)),
                'solve': _milliseconds(lambda: factor.solve_host(rhs))}
    device_vector = cp.asarray(vector)
    rhs = cp.asarray(vector[operators.free])
    weights = integrator._load_columns[1]
    counter = iter(range(1, KERNEL_REPEATS + 2))
    return {'load at a new t': _milliseconds(lambda: integrator._end_load(None, weights + next(counter))),
            'products M x, K x': _milliseconds(lambda: (integrator._products['mass'](device_vector),
                                                        integrator._products['stiffness'](device_vector))),
            'solve': _milliseconds(lambda: factor.solve(rhs))}


def _run_route(model, steps, on_device):
    """(ms per step after the first, s of the start and the first step, {phase: ms}, {quantity: end values}, unknowns)
    of one route; the previous one: host steps, whole-mesh probes."""
    import cupy as cp
    import numpy as np
    _, dimension, cells, stress_probe, damped = model
    physics, probes, support = _physics(dimension, cells, stress_probe, damped)
    physics._device_dynamics = physics._probe_patches = on_device
    dt = _kernel_step()
    cp.cuda.Device().synchronize()
    start = time.perf_counter()
    physics.step(0.0, dt)   # assembles, factors, compiles
    cp.cuda.Device().synchronize()
    first = time.perf_counter() - start
    integrator = physics._integrator
    if integrator.on_device != on_device:
        raise RuntimeError(f'{model[0]}: the {"device" if on_device else "host"} steps did not run')
    start = time.perf_counter()
    for step in range(1, steps + 1):
        physics.step(step * dt, dt)
    series = [np.array(probe.get_data()[1]) for probe in probes]   # evaluates the buffered rows of the device route
    cp.cuda.Device().synchronize()
    per_step = 1e3 * (time.perf_counter() - start) / steps
    found = {'u': np.array(integrator.u), 'v': np.array(integrator.v), 'a': np.array(integrator.a),
             'reactions': np.array(physics.system.reaction(support)),
             'energies': np.array(list(integrator.energies().values())), 'probes': series}
    phases = _phases(physics, on_device)
    if stress_probe and not on_device:   # the host state read by both probe routes
        by_mesh, by_patch = (_shown_probes(physics, probes, patched) for patched in (False, True))
        found['patch difference'] = max(abs(a - b) / abs(b) if b else abs(a) for a, b in zip(by_patch, by_mesh))
        phases['stress probe, whole mesh'] = _milliseconds(lambda: _shown_probes(physics, probes, False))
        phases['stress probe, patch'] = _milliseconds(lambda: _shown_probes(physics, probes, True))
    unknowns = integrator.operators.free.size
    physics._reset_dynamic_state()   # the factor goes before the other route makes its own
    return per_step, first, phases, found, unknowns


def _largest_difference(measured, expected) -> float:
    import numpy as np
    scale = float(np.max(np.abs(expected)))
    return float(np.max(np.abs(measured - expected))) / (scale if scale > 0.0 else 1.0)


def _print_row(name, host, device):
    print(f'  {name:<32}{host:>12.3f}{device:>12.3f}{host / device:>9.1f}x', flush=True)


def _compare_model(model, steps):
    """Print one model's times on both routes and the differences after the same steps."""
    host_step, host_first, host_phases, expected, unknowns = _run_route(model, steps, False)
    device_step, device_first, device_phases, measured, _ = _run_route(model, steps, True)
    print(f"\n{model[0]}: {unknowns} free unknowns, {steps} timed steps\n  {'ms':<32}{'host':>12}{'device':>12}"
          f"{'ratio':>10}")
    _print_row('one step, probes included', host_step, device_step)
    _print_row('start and first step', 1e3 * host_first, 1e3 * device_first)
    for name, device in device_phases.items():
        _print_row(name, host_phases[name], device)
    if 'patch difference' in expected:
        print(f"  {'':<32}{'whole mesh':>12}{'patch':>12}{'ratio':>10}")
        _print_row('stress probe, one record', host_phases['stress probe, whole mesh'],
                   host_phases['stress probe, patch'])
        print(f"  patch against whole mesh on the same state, largest relative difference: "
              f"{expected['patch difference']:.1e}")
    differences = {name: _largest_difference(measured[name], expected[name])
                   for name in ('u', 'v', 'a', 'reactions', 'energies')}
    differences['probe series'] = max(_largest_difference(new, old)
                                      for new, old in zip(measured['probes'], expected['probes']))
    print(f'  device against host after {steps + 1} steps, largest relative differences: '
          + ', '.join(f'{name} {error:.1e}' for name, error in differences.items()), flush=True)


def compare_kernels(large):
    """--kernels: every structured model on both routes."""
    for model in KERNEL_MODELS:
        _compare_model(model, KERNEL_STEPS)
    if large:
        _compare_model(LARGE_KERNEL_MODEL, LARGE_KERNEL_STEPS)


def _run():
    flags = {name: f'--{name}' in sys.argv[1:] for name in ('kernels', 'large', 'host')}
    sys.argv = [argument for argument in sys.argv if argument not in ('--kernels', '--large', '--host')]
    checking = profiler_harness.CHECK_ONLY
    if flags['kernels'] and not checking:
        compare_kernels(flags['large'])
        return
    if flags['host'] and not checking:   # process-wide switches: never in the shared check process
        from open_sol.physics.mechanics.solver_common import FEMSolidCommon
        from open_sol.physics.mechanics.structural_dynamics import DynamicSolid
        DynamicSolid._device_dynamics = FEMSolidCommon._probe_patches = False
    main('solid_dynamics' + '_large' * flags['large'] + '_host' * flags['host'], PARTS, __doc__,
         specs=_large_specs if flags['large'] else _specs, warmup_specs=_warmup_specs)


if __name__ == '__main__':
    _run()
