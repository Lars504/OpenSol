"""Profile transient fluid_flow_3d (D3Q19 lattice Boltzmann) on the gpu: whole models, and the store modes and fp16
populations against the previous step, which wrote every field each lattice step.

Models (cubes of 64^3 or 160^3 cells, one lattice step per runner step): 'duct' (no-slip walls on y and z, periodic
along x, body force), 'obstacle' (the duct around a sphere with interpolated walls and its force) and 'pressure' (the
duct between two pressure faces on x), 2000 steps at 64^3, 500 at 160^3; float32 populations, and '<case>_160_half'
with half_storage. First estimate ~1 min in all (builds and output included); --scale F multiplies the cells per axis
(2: 128^3 and 320^3, ~7 GB of device memory). The parts are synchronised at their edges: the lattice steps, the SI
fields (_publish), the velocity check with its host read and the output are parts of their own.
--previous: the same models on the previous path (every field written and published each step), in a report folder of
their own, for the whole-run comparison.

--kernels: no harness run; every case and size from the same start through N runner steps on three routes: 'previous'
(float32, all fields written and published each step), 'store mode' (float32, the current default) and 'half_storage'.
Prints ms per lattice step alone and per runner step (publishing and checks included), cell updates per second, the
ratio of the runner steps to the previous route and the largest velocity difference from it after the N steps, relative
to the peak speed (synchronised; the first steps, which compile, are not timed). The store mode should differ by 0. A
gain is expected from ~64^3 cells on (an estimate: below that the launch overhead dominates).
Run from any folder: python profiler_solver_fluid_flow_3d.py [--warmup] [--scale F] [--previous] [--no-cprofile]
python profiler_solver_fluid_flow_3d.py --kernels [--scale F] [--steps N]"""
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import profiler_harness  # noqa: E402
from profiler_diffusion_parts import STUDY_LOOP_PARTS, pop_option  # noqa: E402
from profiler_harness import STUDY_PARTS, main  # noqa: E402

FLOW = 'open_sol.physics.fluid.solver3d'
PARTS = STUDY_PARTS + STUDY_LOOP_PARTS + tuple((f'{FLOW}:FluidPhysics3D.{method}', f'fluid: {label}')
                                               for method, label in (
    ('prepare', 'prepare (allocation)'),
    ('finalize', 'finalize'),
    ('_refresh_lattice', '_refresh_lattice (fluid mask, dt, wall tables)'),
    ('_wall_tables', '_wall_tables (interpolated wall links, host)'),
    ('_start_from_initial_flow', '_start_from_initial_flow (equilibrium populations)'),
    ('advance_ticks', 'advance_ticks (rest of the hand-off)'),
    ('step', 'step (rest of a runner step)'),
    ('_prepare_lattice', '_prepare_lattice (rates, forces, faces)'),
    ('_run_steps', '_run_steps (lattice steps, 1 launch each)'),
    ('_velocity_change', '_velocity_change (NaN / Mach check, 1 launch + host read)'),
    ('_publish', '_publish (SI fields, 1 launch)'),
    ('scalars', 'scalars (momentum-exchange force)'),
)) + (('open_sol.physics.fluid.renderer:FluidRenderer3D.device_field', 'renderer: FluidRenderer3D.device_field'),)
CELL = 1e-6                # m
VISCOSITY = 1e-3           # Pa s
DENSITY = 1000.0           # kg/m^3
LATTICE_STEP = CELL ** 2 / (6.0 * VISCOSITY / DENSITY)   # s, at relaxation_time 1
START_SPEED = 0.02         # m/s, lattice Mach ~6e-3
FORCE = 1e5                # N/m^3 along x
PRESSURE_DROP = 20.0       # Pa
CASES = ('duct', 'obstacle', 'pressure')
SIZES = ((64, 2000), (160, 500))    # (cells per axis, lattice steps)
WARMUP_CELLS, WARMUP_STEPS = 24, 5
ROUTES = (('previous', 'single', True), ('store mode', 'single', False), ('half_storage', 'half_storage', False))
KERNEL_STEPS = 200         # timed runner steps of --kernels
UNTIMED_STEPS = 5          # before them: compiles, memory pool


def _model(case, cells, steps, precision='single'):
    """Transient ModelSpec of one case in a cube of `cells` per axis over `steps` lattice steps."""
    from open_sol.model.schema import TIME_DEPENDENT_STUDY
    from open_sol.model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec,
                                     ModelSpec, PhysicsSpec, SolverDefaultsSpec, SolverSpec, StudySpec)
    size = cells * CELL
    features = [FeatureSpec('walls', 'wall', ['y_lo', 'y_hi', 'z_lo', 'z_hi']),
                FeatureSpec('start', 'initial_velocity', ['all'], {
                    'u_x': f'{START_SPEED!r} * (1 + 0.3 * sin(2 * pi * y / {size!r}) * cos(2 * pi * z / {size!r}))',
                    'u_y': 0.0, 'u_z': 0.0, 'pressure': 0.0})]
    if case == 'pressure':
        features += [FeatureSpec('inlet', 'pressure', ['x_lo'], {'pressure': PRESSURE_DROP}),
                     FeatureSpec('outlet', 'pressure', ['x_hi'], {'pressure': 0.0})]
    else:
        features += [FeatureSpec('periodic_x', 'periodic', ['x_lo', 'x_hi']),
                     FeatureSpec('drive', 'body_force', ['all'], {'f_x': FORCE, 'f_y': 0.0, 'f_z': 0.0})]
    geometry, derived = [], []
    materials = [MaterialSpec('liquid', properties={'viscosity': VISCOSITY, 'rho': DENSITY}, selection=['all'])]
    if case == 'obstacle':
        geometry.append(GeometrySpec('sphere', 'sphere', {'cx': 0.35 * size, 'cy': 0.5 * size, 'cz': 0.5 * size,
                                                          'r': 0.15 * size}))
        materials.append(MaterialSpec('solid', properties={'viscosity': 0.0, 'rho': DENSITY}, selection=['sphere']))
        derived.append(DerivedValueSpec('drag', 'fluid_solid_force_x', operation='expression'))
    solvers, roles = [], {}
    if precision != 'single':
        solvers.append(SolverSpec('stepper_populations', 'explicit_kernels', {'precision': precision}))
        roles['stepper'] = 'stepper_populations'
    return ModelSpec(
        title=f'fluid_flow_3d profile: {case}, {cells}^3 cells, {precision}',
        domain=DomainSpec(size_x=size, size_y=size, size_z=size),
        solver_defaults=SolverDefaultsSpec(backend='gpu', conformal_boundaries=case == 'obstacle'),
        geometry=geometry, materials=materials, solvers=solvers,
        physics=[PhysicsSpec('fluid', 'fluid_flow_3d', settings={'time_mode': 'transient'}, features=features,
                             solvers=roles)],
        mesh=MeshSpec(mode='uniform', dx=CELL),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': steps * LATTICE_STEP, 'n_snapshots': 1}),
        derived_values=derived)


def _scaled(count, scale):
    return max(16, round(count * scale))


def _specs(scale, previous):
    """{run: ModelSpec} of the profiled models; previous: every flow of this process steps on the previous path."""
    if previous:
        from open_sol.physics.fluid.solver3d import FluidPhysics3D
        FluidPhysics3D._store_every_step = True
    specs = {f'{case}_{cells}': _model(case, _scaled(cells, scale), steps) for cells, steps in SIZES for case in CASES}
    if not previous:
        cells, steps = SIZES[-1]
        specs.update({f'{case}_{cells}_half': _model(case, _scaled(cells, scale), steps, 'half_storage')
                      for case in CASES})
    return specs


def _warmup_specs(previous):
    """Small runs of the same kernel variants."""
    precisions = ('single',) if previous else ('single', 'half_storage')
    return {f'{case}_{precision}': _model(case, WARMUP_CELLS, WARMUP_STEPS, precision)
            for precision in precisions for case in ('duct', 'obstacle')}


# ---- --kernels ----
def _measured(spec, store_every_step, n_steps):
    """(host lattice velocity after UNTIMED_STEPS + n_steps runner steps, ms per lattice step, ms per runner step) of a
    freshly built flow; the solver alone, no study loop."""
    from open_sol.core.backend import cp, synchronize, to_host
    from open_sol.model.builder import build
    session = build(spec, log=lambda level, message: None)
    try:
        flow = session.physics['fluid']
        flow._store_every_step = store_every_step
        dt = flow.dt_limit()
        _, t = flow.advance_ticks(UNTIMED_STEPS, 0.0, dt, math.inf)
        synchronize('gpu')
        start = time.perf_counter()
        n_run, t = flow.advance_ticks(n_steps, t, dt, math.inf)
        synchronize('gpu')
        runner_ms = 1e3 * (time.perf_counter() - start) / n_steps
        if n_run != n_steps or flow.total_steps != UNTIMED_STEPS + n_steps:
            raise RuntimeError(f'expected {UNTIMED_STEPS + n_steps} lattice steps, ran {flow.total_steps}')
        velocity = to_host(flow.lattice_velocity)
        start = time.perf_counter()
        flow._run_steps(n_steps)
        synchronize('gpu')
        kernel_ms = 1e3 * (time.perf_counter() - start) / n_steps
    finally:
        session.close()
        cp.get_default_memory_pool().free_all_blocks()
    return velocity, kernel_ms, runner_ms


def compare_kernels(scale, n_steps):
    """Print the time of every route per case and size, and its velocity difference from the previous one."""
    import numpy as np

    from open_sol.core.backend import gpu_available
    if not gpu_available():
        raise SystemExit('--kernels compares gpu kernels: no usable GPU')
    if n_steps < 1:
        raise SystemExit(f'--steps must be >= 1, got {n_steps}')
    print(f'{"case":10s} {"cells":>7s} {"route":13s} {"lattice step ms":>16s} {"runner step ms":>15s} '
          f'{"1e9 cells/s":>12s} {"ratio":>6s} {"velocity difference":>20s}')
    for base_cells, _ in SIZES:
        cells = _scaled(base_cells, scale)
        for case in CASES:
            reference = reference_ms = None
            for label, precision, store_every_step in ROUTES:
                velocity, kernel_ms, runner_ms = _measured(_model(case, cells, n_steps, precision), store_every_step,
                                                           n_steps)
                if reference is None:
                    reference, reference_ms = velocity, runner_ms
                difference = float(np.max(np.abs(velocity - reference)) / np.max(np.abs(reference)))
                print(f'{case:10s} {cells:5d}^3 {label:13s} {kernel_ms:16.3f} {runner_ms:15.3f} '
                      f'{cells ** 3 / (1e6 * runner_ms):12.2f} {reference_ms / runner_ms:6.2f} {difference:20.2e}',
                      flush=True)


if __name__ == '__main__':
    cells_scale = pop_option('scale', 1.0)
    timed_steps = pop_option('steps', KERNEL_STEPS, int)
    PREVIOUS = '--previous' in sys.argv
    if PREVIOUS:
        sys.argv.remove('--previous')
    KERNELS = '--kernels' in sys.argv
    if KERNELS:
        sys.argv.remove('--kernels')
    if KERNELS and not profiler_harness.CHECK_ONLY:   # a CHECK_ONLY batch must reach main()
        compare_kernels(cells_scale, timed_steps)
    else:
        main('fluid_flow_3d' + ('_previous' if PREVIOUS else '')
             + ('' if cells_scale == 1.0 else f'_x{cells_scale:g}'), PARTS, __doc__,
             specs=lambda: _specs(cells_scale, PREVIOUS), warmup_specs=lambda: _warmup_specs(PREVIOUS))
