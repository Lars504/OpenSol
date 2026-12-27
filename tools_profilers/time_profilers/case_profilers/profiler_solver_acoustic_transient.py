"""Profile pressure_acoustics_transient on the gpu: the device steps of the explicit scheme (transient_device: one fused
launch per step, multi-step graphs) and of the Newmark scheme (cuDSS solve, device right-hand side and update).
Whole models (a gaussian pressure pulse in air, a moving wall, a held pressure, rho c impedance walls, a probe; dofs
about), run by the study: 'explicit_triangles_small' (P1, 1e4, 2000 steps) and 'explicit_triangles' (3e5, 2000 steps),
'explicit_tetrahedra_small' (P1, 1e4, 1000 steps) and 'explicit_tetrahedra' (3e5, 1000 steps), 'newmark_triangles_small'
(P2, 1e4, 200 steps), 'newmark_triangles' (3e5, 100 steps) and 'newmark_tetrahedra_small' (P2, 1e4, 200 steps); --large
adds 'newmark_tetrahedra' (P1, 3e5, 50 steps: a cuDSS factor of several GB). About 60 s by estimate, most of it mesh and
host assembly of the 3e5 runs; --runs picks some, --warmup runs the small models first. --host-steps runs the same
models on the host steps the device ones replace (the previous route, same cuDSS back end): the whole-run comparison.
--kernels instead steps grid models with every boundary kind on both routes from one state over N steps (gpu backend,
one build each) and prints ms per step, their ratio, factorisations and the largest relative differences of p and of the
energy tallies; ~1e4 and ~3e5 dofs of the same four kinds, with --large the 3e5 Newmark tetrahedra and 1e6 explicit
triangles. By estimate the device steps pay from ~2e3 (explicit) and ~1e4 dofs (Newmark). Run from any folder:
python profiler_solver_acoustic_transient.py [--large] [--host-steps] [--warmup] [--runs NAME ...] [--no-cprofile]
python profiler_solver_acoustic_transient.py --kernels [--large]"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import profiler_harness  # noqa: E402
from profiler_em_bor_fdtd_common import take_flag  # noqa: E402
from profiler_harness import SOLVER_ROLE_PARTS, STUDY_PARTS, main  # noqa: E402

TYPE_NAME = 'pressure_acoustics_transient'
RHO, SPEED = 1.2, 343.0                 # air
SIZE = (0.2, 0.1, 0.1)                  # m, the window (triangles: x and y)
PULSE = {'signal': 'gaussian_pulse', 'width': 1e-4, 'delay': 2e-4}
# run: (tetrahedra, scheme, discretization, cells along x, steps); dofs ~ cells^2 / 2 (P1 triangles), 2 cells^2 (P2),
# cells^3 / 4 (P1 tetrahedra), 2 cells^3 (P2)
SMALL_RUNS = {'explicit_triangles_small': (False, 'explicit', 'linear', 142, 2000),
              'explicit_tetrahedra_small': (True, 'explicit', 'linear', 34, 1000),
              'newmark_triangles_small': (False, 'newmark', 'quadratic', 70, 200),
              'newmark_tetrahedra_small': (True, 'newmark', 'quadratic', 17, 200)}
RUNS = {'explicit_triangles': (False, 'explicit', 'linear', 776, 2000),
        'explicit_tetrahedra': (True, 'explicit', 'linear', 106, 1000),
        'newmark_triangles': (False, 'newmark', 'quadratic', 388, 100)}
LARGE_RUNS = {'newmark_tetrahedra': (True, 'newmark', 'linear', 106, 50)}
CFL_SHAPE = {False: 0.7, True: 0.35}    # explicit dt ~ this x h / c (definition_transient._EXPLICIT_CFL_SHAPE)
# --kernels: (label, kind of selftests_transient_device.route_physics, cells along x, scheme, order, steps timed)
GRID_MODELS = (('explicit P1 triangles 1e4', 'planar', 142, 'explicit', 1, 256),
               ('explicit P1 triangles 3e5', 'planar', 776, 'explicit', 1, 128),
               ('explicit P1 axisymmetric 1e4', 'axisymmetric', 142, 'explicit', 1, 256),
               ('explicit P1 tetrahedra 1e4', 'tetrahedra', 34, 'explicit', 1, 256),
               ('explicit P1 tetrahedra 3e5', 'tetrahedra', 106, 'explicit', 1, 64),
               ('Newmark P2 triangles 1e4', 'planar', 70, 'newmark', 2, 50),
               ('Newmark P2 triangles 3e5', 'planar', 388, 'newmark', 2, 20),
               ('Newmark P2 tetrahedra 1e4', 'tetrahedra', 17, 'newmark', 2, 50))
LARGE_GRID_MODELS = (('explicit P1 triangles 1e6', 'planar', 1414, 'explicit', 1, 64),
                     ('Newmark P1 tetrahedra 3e5', 'tetrahedra', 106, 'newmark', 1, 10))
WARM_TICKS = 96   # untimed steps first: compiles, the eager and the captured use of the 32 step blocks

SOLVER = 'open_sol.physics.acoustics.solver_transient_fem:PressureAcousticsTransientPhysics'
DEVICE = 'open_sol.physics.acoustics.transient_device'
# no part below ExplicitDeviceStepper.advance: its launches run inside a graph capture (no timer may synchronise there)
PARTS = STUDY_PARTS + SOLVER_ROLE_PARTS + tuple((f'{SOLVER}.{method}', f'physics: {method}') for method in (
    'prepare', 'finalize', '_build', '_assemble_operators', '_apply_boundaries', '_probe_maps', '_lump', '_initialize',
    'advance_ticks', 'step', '_advance_scheme', '_device_stepper', '_factor_newmark', '_newmark_step', '_explicit_step',
    '_record_probes', '_host_state', '_energy', '_publish', '_element_velocity', 'conservation_records',
)) + (
    (f'{DEVICE}:ExplicitDeviceStepper.__init__', 'device steps: explicit __init__ (tables, uploads)'),
    (f'{DEVICE}:ExplicitDeviceStepper.advance', 'device steps: explicit advance'),
    (f'{DEVICE}:NewmarkDeviceStepper.__init__', 'device steps: Newmark __init__ (tables, uploads)'),
    (f'{DEVICE}:NewmarkDeviceStepper.advance', 'device steps: Newmark advance (solve apart)'),
    ('open_sol.core.step_tables:StepTable._fill', 'device steps: signal table refill'),
    ('open_sol.model.tetrahedral_meshing:tetrahedralize', 'build: tetrahedralize'),
    ('open_sol.fem.mesh3d:build_tetrahedron_mesh', 'build: build_tetrahedron_mesh (faces, adjacency)'),
)


def _spec(tetrahedra, scheme, discretization, cells, steps):
    """The pulse model of one run on the gpu backend; the duration gives `steps` scheme steps (explicit: about)."""
    from open_sol.core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
    from open_sol.model.schema import TIME_DEPENDENT_STUDY
    from open_sol.model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                                     PhysicsSpec, SolverDefaultsSpec, SolverSpec, StudySpec)
    element = SIZE[0] / cells
    explicit = scheme == 'explicit'
    time_step = element / SPEED * (0.9 * CFL_SHAPE[tetrahedra] if explicit else 1.0)
    point = dict(zip('xyz', (0.15, 0.052, 0.047)[:3 if tetrahedra else 2]))
    features = [
        FeatureSpec('pulse', 'initial_pressure', ['all'], {'pressure': 'exp(-((x - 0.06) / 0.02)**2)'}),
        FeatureSpec('absorbing', 'impedance', ['x_hi']),
        FeatureSpec('wall', 'vibrating_boundary', ['y_lo'], {'quantity': 'velocity', 'amplitude': 1e-3, **PULSE}),
        FeatureSpec('held', 'prescribed_pressure', ['y_hi'], {'amplitude': 0.5, **PULSE}),
        FeatureSpec('probe', 'pressure_probe', ['probe_point'])]
    settings = {'discretization': discretization, 'scheme': scheme, 'time_step': 1e-3 if explicit else time_step}
    kind = {'kind': TETRAHEDRON_MESH, 'mesher': 'builtin'} if tetrahedra else {'kind': TRIANGLE_MESH}
    size = dict(zip(('size_x', 'size_y', 'size_z'), SIZE[:3 if tetrahedra else 2]))
    physics = PhysicsSpec(TYPE_NAME, TYPE_NAME, settings=settings, features=features)
    solvers = []
    if not explicit:   # Automatic is host SuperLU: only a cuDSS factor steps on the device
        physics.solvers = {'linear': 'direct'}
        solvers = [SolverSpec('direct', 'sparse_direct', {'back_end': 'cudss'})]
    return ModelSpec(
        title=f'Profile: transient acoustics ({scheme}, {cells} cells)', domain=DomainSpec(**size),
        geometry=[GeometrySpec('probe_point', 'point', point)],
        materials=[MaterialSpec('air', properties={'rho': RHO, 'sound_speed': SPEED}, selection=['all'])],
        physics=[physics], meshes=[MeshSpec(name='fluid', mode='uniform', dx=element, **kind)], solvers=solvers,
        solver_defaults=SolverDefaultsSpec(backend='gpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': steps * time_step}))


def _specs(large):
    return {run: _spec(*values) for run, values in {**SMALL_RUNS, **RUNS, **(LARGE_RUNS if large else {})}.items()}


# ---- --kernels: the device steps against the host steps from one state ----
def _timed_ticks(physics, t, dt, steps):
    """(ms per step, end time) of a hand-off chunk between device synchronisations."""
    import cupy as cp
    cp.cuda.Device().synchronize()
    start = time.perf_counter()
    _, t = physics.advance_ticks(steps, t, dt)
    cp.cuda.Device().synchronize()
    return 1e3 * (time.perf_counter() - start) / steps, t


def _tallies(physics):
    """(energy terms, balance residual) of the physics' conservation record."""
    record, = physics.conservation_records()
    names = ('load_work', 'held_reaction_work', 'damping_loss', 'energy_now')
    return [record['terms'][name] for name in names], record['residual']


def _compare_model(label, kind, cells, scheme, order, steps):
    """Print one grid model's ms per step on both routes and their differences after the same steps."""
    import numpy as np
    from open_sol.physics.acoustics.selftests_transient_device import route_physics
    device, host = (route_physics(kind, cells, scheme, order, 'gpu', on_device=chosen) for chosen in (True, False))
    dt = device.dt_limit()
    _, t = device.advance_ticks(WARM_TICKS if scheme == 'explicit' else 4, 0.0, dt)
    host.restore_solution(device.solution_state())
    if scheme == 'newmark':   # the host route's factorisation, out of the timed steps
        host._factor_newmark(dt)
    factorizations = [0 if physics.linear_solver is None else physics.linear_solver.work_counters()['factorizations']
                      for physics in (host, device)]
    taken = device.n_device_substeps
    host_ms, _ = _timed_ticks(host, t, dt, steps)
    device_ms, _ = _timed_ticks(device, t, dt, steps)
    if device.n_device_substeps - taken != steps or host.n_device_substeps:
        raise RuntimeError(f'{label}: the routes did not run as asked (cuDSS missing or refused?)')
    counts = [(0 if physics.linear_solver is None else physics.linear_solver.work_counters()['factorizations']) - before
              for physics, before in zip((host, device), factorizations)]
    pressures = [physics.fem_field('p')[1] for physics in (host, device)]
    (host_terms, host_balance), (device_terms, device_balance) = _tallies(host), _tallies(device)
    scale = max(abs(value) for value in host_terms)
    pressure_difference = np.abs(pressures[1] - pressures[0]).max() / np.abs(pressures[0]).max()
    tally_difference = max(abs(a - b) for a, b in zip(device_terms, host_terms)) / scale
    print(f'  {label:<30}{device._n_active:>10}{steps:>7}{host_ms:>12.4f}{device_ms:>12.4f}{host_ms / device_ms:>8.1f}x'
          f'{counts[0]:>6} /{counts[1]:>3}{pressure_difference:>11.1e}{tally_difference:>11.1e}'
          f'{host_balance:>11.1e}{device_balance:>11.1e}', flush=True)
    for physics in (host, device):
        physics._drop_stepper()
        physics._release_factors()


def compare_kernels(large):
    """--kernels: every grid model on both routes."""
    print(f"  {'ms per step':<30}{'dofs':>10}{'steps':>7}{'host':>12}{'device':>12}{'ratio':>9}{'factors h/d':>12}"
          f"{'diff p':>10}{'tallies':>11}{'balance h':>11}{'balance d':>11}")
    for model in GRID_MODELS + (LARGE_GRID_MODELS if large else ()):
        _compare_model(*model)


def _host_steps():
    """The previous route for whole runs: every device step off (a private switch, read at the build and per step)."""
    from open_sol.physics.acoustics.solver_transient_fem import PressureAcousticsTransientPhysics
    PressureAcousticsTransientPhysics._device_steps_allowed = False


if __name__ == '__main__':
    LARGE, KERNELS, HOST_STEPS = take_flag('--large'), take_flag('--kernels'), take_flag('--host-steps')
    if KERNELS and not profiler_harness.CHECK_ONLY:   # a CHECK_ONLY batch must reach main()
        compare_kernels(LARGE)
    else:
        if HOST_STEPS and not profiler_harness.CHECK_ONLY:
            _host_steps()
        main('acoustic_transient' + ('_large' if LARGE else '') + ('_host_steps' if HOST_STEPS else ''), PARTS, __doc__,
             specs=lambda: _specs(LARGE),
             warmup_specs=lambda: {run: _spec(*values) for run, values in SMALL_RUNS.items()},
             note='host steps (the previous route)' if HOST_STEPS else '')
