"""Profile the enthalpy Newton of heat phase_change on tensor grids (HeatPhysics._solve_phase_change) on the gpu: a
square (cube) of wax at its melting point melting from two hot faces, whole models through api.run. Runs: 'stefan_2d_64'
(4096 cells, 20 steps: launches and host reads dominate), 'stefan_2d_512' (262144 cells, 8 steps) and 'stefan_3d_40'
(64000 cells, 8 steps); every cell is a phase cell. Parts: the Newton's kernels per phase (PhaseNewtonWork: start,
linearisation, direction, trial, residual, the read), the capacity refresh (first iterate: whole window, later ones:
refresh_cells), the linear solver's set-up, the linear solve, transfers. Estimated (not measured) below a minute; --size
N adds a 2D run
of N x N cells (8 steps).
--kernels: no profile, the kernels against the array form they replaced (one cupy call per operation, one host read per
inversion step, kept below) on identical input: whole steps of two equal solvers (time without the linear solves, the
largest T difference) and one line-search trial of one state (time, recovered T, norms). Run from any folder:
python profiler_solver_heat_phase_change.py [--kernels] [--size N] [--repeat N] [--no-cprofile] [--runs NAME ...]"""
import functools
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import profiler_harness  # noqa: E402
from profiler_diffusion_parts import (COMMON_PARTS, DIFFUSION_SYSTEM, TENSOR_DIFFUSION_PARTS, methods,  # noqa: E402
                                      pop_option)

PARTS = (COMMON_PARTS + TENSOR_DIFFUSION_PARTS + methods(DIFFUSION_SYSTEM, ('refresh_cells',), 'DiffusionSystem')
         + methods('open_sol.physics.heat.solver:HeatPhysics', (
             'prepare', 'finalize', 'step', '_assemble', '_capacity_over_dt', '_phase_newton_work',
             '_solve_phase_change', 'phase_indicator'), 'heat')
         + methods('open_sol.physics.heat.phase_change:PhaseNewtonWork', (
             'start', 'linearise', 'direct', 'trial', 'residual', 'store_start_norm', 'read_trial', 'accept'),
             'enthalpy Newton'))

CELL = 2e-4                    # m
TIME_STEP = 1.0                # s: the front crosses ~5 cells in the first step, then ~1 per step
MELT_T, INTERVAL = 300.0, 1.0  # K: T_pc, dT
START_T = MELT_T - 0.5 * INTERVAL   # K, T0: the solid edge of the interval
HOT_T = 360.0                  # K
LATENT = 1e5                   # J/kg
CONDUCTIVITY, DENSITY, CAPACITY = 1.0, 1000.0, 1000.0   # W/(m K), kg/m^3, J/(kg K)
MODELS = {'stefan_2d_64': (64, 2, 20), 'stefan_2d_512': (512, 2, 8), 'stefan_3d_40': (40, 3, 8)}   # cells, axes, steps
WARMUP_STEPS = 1               # --kernels: the first step (kernel compiles) is not timed
TRIAL_REPEATS = 30             # --kernels: timed trials after one untimed


def stefan_spec(cells, dimensions, steps):
    """The melting square / cube of `cells` per axis, x_lo and y_lo held at HOT_T."""
    from open_sol.model.spec import DomainSpec, FeatureSpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec, StudySpec
    size = cells * CELL
    depth = {'size_z': size} if dimensions == 3 else {}
    features = [FeatureSpec('hot_walls', 'temperature', ['x_lo', 'y_lo'], {'temperature': HOT_T}),
                FeatureSpec('melting', 'phase_change', ['all'], {'T_pc': MELT_T, 'dT': INTERVAL, 'L': LATENT})]
    return ModelSpec(
        title=f'Profile: phase change, {cells} cells per axis, {dimensions}D',
        domain=DomainSpec(size_x=size, size_y=size, **depth),
        materials=[MaterialSpec('wax', properties={'k': CONDUCTIVITY, 'rho': DENSITY, 'cp': CAPACITY},
                                selection=['all'])],
        physics=[PhysicsSpec('heat', 'heat', settings={'T0': START_T, 'time_mode': 'transient',
                                                       'time_step': TIME_STEP}, features=features)],
        mesh=MeshSpec(mode='uniform', dx=CELL),
        study=StudySpec(type='time_dependent', settings={'duration': steps * TIME_STEP}))


# ---- --kernels: the array form ----
def array_form_solve(solver, time_step):
    """HeatPhysics._solve_phase_change with one cupy call per operation: the same scheme and decisions (every phase cell
    free, as in these models)."""
    from open_sol.physics.heat.phase_change import invert_phase_enthalpy, phase_fraction
    from open_sol.physics.heat.solver import PHASE_MAX_ITERATIONS, PHASE_MIN_STEP_SCALE, PHASE_TOLERANCE
    xp, system = solver.xp, solver.system
    dtype, phase = system.dtype, solver._phase
    cells, centre, width, latent = (phase[key] for key in ('cells', 'centre', 'width', 'latent'))
    zeros = xp.zeros(cells.shape, dtype=dtype)
    if solver._phase_drive is not None:
        system.add_cell_loss(cells, zeros, -solver._phase_drive[1])
    materials = solver.domain.materials
    density = materials.rho.reshape(-1)[phase['grid_cells']].astype(xp.float64)
    heat_capacity = materials.cp.reshape(-1)[phase['grid_cells']].astype(xp.float64)
    if not bool(xp.all((density > 0.0) & (heat_capacity > 0.0))):
        raise ValueError('phase change needs rho > 0 and cp > 0')
    mass = density * system.cell_area.reshape(-1)[cells].astype(xp.float64)
    storage = mass / time_step
    unknown = system.unknown
    start_unknown, iterate = unknown.copy(), unknown.copy()
    start_temperature = start_unknown[cells].astype(xp.float64) + solver.T0
    start_fraction, _ = phase_fraction(start_temperature, centre, width, xp)
    temperature, drive_old = start_temperature, zeros
    for iteration in range(PHASE_MAX_ITERATIONS):
        fraction, slope = phase_fraction(temperature, centre, width, xp)
        enthalpy = heat_capacity * (temperature - start_temperature) + latent * (fraction - start_fraction)
        enthalpy_slope = heat_capacity + latent * slope
        solver._phase_capacity = (cells, mass * latent * slope)
        drive = (-storage * enthalpy).astype(dtype)
        system.add_cell_loss(cells, zeros, drive - drive_old)
        drive_old = drive
        solver._phase_drive = (cells, drive)
        if not system.refresh_capacity(solver._capacity_over_dt(time_step)):
            solver._assemble(time_step)
        xp.copyto(unknown, start_unknown)
        unknown[cells] = (temperature - solver.T0).astype(dtype)
        system.build_rhs(solver._Q_window, solver._applied_source_window)
        xp.copyto(unknown, iterate)
        system.solve()
        fixed_values = system.fixed_values.reshape(-1)
        start_norm = float(xp.linalg.norm(solver._linear_residual(iterate - fixed_values)))
        direction = unknown - iterate
        enthalpy_step = enthalpy_slope * (unknown[cells].astype(xp.float64) + solver.T0 - temperature)
        step_scale = 1.0
        while True:
            trial = iterate + step_scale * direction
            recovered = invert_phase_enthalpy(enthalpy + step_scale * enthalpy_step, start_temperature, start_fraction,
                                              heat_capacity, latent, centre, width,
                                              trial[cells].astype(xp.float64) + solver.T0, xp)
            trial[cells] = (recovered - solver.T0).astype(dtype)
            change = float(xp.max(xp.abs(recovered - temperature) / width))
            if step_scale == 1.0 and change <= PHASE_TOLERANCE:
                break
            residual = solver._linear_residual(trial - fixed_values)
            recovered_fraction, _ = phase_fraction(recovered, centre, width, xp)
            exact = (heat_capacity * (recovered - start_temperature)
                     + latent * (recovered_fraction - start_fraction))
            linearised = enthalpy + enthalpy_slope * (recovered - temperature)
            residual[cells] += (storage * (exact - linearised)).astype(dtype)
            if float(xp.linalg.norm(residual)) < start_norm or step_scale <= PHASE_MIN_STEP_SCALE:
                break
            step_scale *= 0.5
        xp.copyto(iterate, trial)
        xp.copyto(unknown, trial)
        temperature = recovered
        if iteration:
            solver.phase_iterations += 1
        if step_scale == 1.0 and change <= PHASE_TOLERANCE:
            return
    solver.runtime_warnings.append('array form: not converged')


def build_solver(cells, dimensions, array_form):
    """HeatPhysics script of stefan_spec's model; array_form: its phase-change solve replaced by array_form_solve."""
    from open_sol.core.domain import Domain
    from open_sol.core.domain3d import Domain3D
    from open_sol.physics.heat.boundaries import BCSide, HeatBoundaryConfig
    from open_sol.physics.heat.solver import HeatPhysics
    size = cells * CELL
    domain = (Domain3D.uniform(size, size, size, CELL, backend='gpu') if dimensions == 3
              else Domain.uniform(size, size, CELL, npml=0, verbose=False, backend='gpu'))
    bcs = HeatBoundaryConfig(**{face: BCSide('dirichlet', value=HOT_T) for face in ('x_lo', 'y_lo')})
    solver = HeatPhysics(domain, bcs, T0=START_T, tol=1e-10, time_mode='transient', time_step=TIME_STEP)
    materials = domain.materials
    for name, value in (('k_xx', CONDUCTIVITY), ('k_yy', CONDUCTIVITY), ('k_zz', CONDUCTIVITY), ('rho', DENSITY),
                        ('cp', CAPACITY)):
        getattr(materials, name)[...] = value
    solver.add_phase_change(domain.xp.ones(tuple(materials.shape), dtype=bool), MELT_T, INTERVAL, LATENT)
    if array_form:
        solver._solve_phase_change = functools.partial(array_form_solve, solver)
    return solver


def timed_steps(solver, steps):
    """(s per step, s per step inside the linear solves and their set-up, Newton solves per step) of `steps` steps after
    WARMUP_STEPS untimed ones."""
    from open_sol.core.backend import synchronize
    inside = [0.0]

    def wrap(name):
        function = getattr(solver.system, name)

        def timed(*args, **kwargs):
            synchronize('gpu')
            start = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                synchronize('gpu')
                inside[0] += time.perf_counter() - start
        setattr(solver.system, name, timed)
    for name in ('solve', '_factorize_solver'):
        wrap(name)
    for step in range(WARMUP_STEPS):
        solver.step(step * TIME_STEP, TIME_STEP)
    inside[0], iterations = 0.0, solver.phase_iterations
    synchronize('gpu')
    start = time.perf_counter()
    for step in range(WARMUP_STEPS, WARMUP_STEPS + steps):
        solver.step(step * TIME_STEP, TIME_STEP)
    synchronize('gpu')
    seconds = time.perf_counter() - start
    return seconds / steps, inside[0] / steps, (solver.phase_iterations - iterations) / steps + 1.0


def compare_trial(solver):
    """One line-search trial (trial vector, inversion, change, corrected residual norm) from the solver's state toward
    a solution up to 5 K away: ({form: s per trial}, largest |T difference| / T, relative differences of the change and
    the norm). Leaves the solver's Newton work unusable for further steps."""
    import cupy as cp

    from open_sol.core.backend import synchronize
    from open_sol.physics.heat.phase_change import invert_phase_enthalpy, phase_fraction
    system, work = solver.system, solver._phase_work
    materials = solver.domain.materials
    fixed_values = system.fixed_values.reshape(-1)
    if not work.start(system.unknown, system.cell_area, materials.rho, materials.cp, solver.T0, TIME_STEP):
        raise RuntimeError('the profiled state has no rho or cp')
    work.linearise()
    solution = system.unknown + cp.random.RandomState(3).uniform(0.0, 5.0, system.unknown.size).astype(system.dtype)
    work.direct(solution, fixed_values)
    trial_vector = cp.empty_like(solution)

    def kernels():
        work.trial(1.0, trial_vector, fixed_values)
        work.residual(system.A_solve, system.rhs, corrected=True)
        change, norm, _ = work.read_trial()
        return work.recovered, change, norm

    def arrays():
        cells = work.cells
        trial = work.iterate + 1.0 * work.direction
        recovered = invert_phase_enthalpy(
            work.enthalpy + 1.0 * work.enthalpy_step, work.start_temperature, work.start_fraction, work.heat_capacity,
            work.latent, work.centre, work.width, trial[cells].astype(cp.float64) + solver.T0, cp)
        trial[cells] = (recovered - solver.T0).astype(system.dtype)
        change = float(cp.max(cp.abs(recovered - work.temperature) / work.width))
        residual = solver._linear_residual(trial - fixed_values)
        fraction, _ = phase_fraction(recovered, work.centre, work.width, cp)
        exact = (work.heat_capacity * (recovered - work.start_temperature)
                 + work.latent * (fraction - work.start_fraction))
        linearised = work.enthalpy + work.enthalpy_slope * (recovered - work.temperature)
        residual[cells] += (work.mass / TIME_STEP * (exact - linearised)).astype(system.dtype)
        return recovered, change, float(cp.linalg.norm(residual))

    seconds, results = {}, {}
    for form, function in (('kernels', kernels), ('arrays', arrays)):
        function()   # compiles
        synchronize('gpu')
        start = time.perf_counter()
        for _ in range(TRIAL_REPEATS):
            results[form] = function()
        synchronize('gpu')
        seconds[form] = (time.perf_counter() - start) / TRIAL_REPEATS
    (recovered, change, norm), (reference, reference_change, reference_norm) = results['kernels'], results['arrays']
    return (seconds, float(cp.max(cp.abs(recovered - reference) / reference)),
            abs(change - reference_change) / reference_change, abs(norm - reference_norm) / reference_norm)


def compare_kernels(models):
    """Print kernels against the array form for every model."""
    import cupy as cp

    from open_sol.core.backend import gpu_available
    if not gpu_available():
        raise SystemExit('--kernels compares gpu kernels: no usable GPU')
    for name, (cells, dimensions, steps) in models.items():
        solvers = {form: build_solver(cells, dimensions, form == 'arrays') for form in ('arrays', 'kernels')}
        timings = {form: timed_steps(solver, steps) for form, solver in solvers.items()}
        print(f'\n{name}: {cells ** dimensions} cells, {steps} steps after {WARMUP_STEPS} untimed', flush=True)
        for form, (seconds, inside, solves) in timings.items():
            print(f'  {form:8s} {1e3 * seconds:10.3f} ms per step, {1e3 * inside:10.3f} ms of it in linear solves and '
                  f'their set-up, {1e3 * (seconds - inside):10.3f} ms beside them ({solves:.1f} solves per step)')
        beside = {form: seconds - inside for form, (seconds, inside, _) in timings.items()}
        rises = [solver.system.unknown for solver in solvers.values()]
        difference = float(cp.max(cp.abs(rises[0] - rises[1]))) / (HOT_T - START_T)
        print(f'  arrays / kernels: {timings["arrays"][0] / timings["kernels"][0]:.2f} per step, '
              f'{beside["arrays"] / beside["kernels"]:.2f} beside the linear solves; largest T difference / rise '
              f'{difference:.2e}')
        for form, solver in solvers.items():
            for warning in solver.runtime_warnings:
                print(f'  {form}: {warning}')
        seconds, temperature, change, norm = compare_trial(solvers['kernels'])
        print(f'  one line-search trial: arrays {1e3 * seconds["arrays"]:.3f} ms, kernels '
              f'{1e3 * seconds["kernels"]:.3f} ms, ratio {seconds["arrays"] / seconds["kernels"]:.1f}; relative '
              f'differences: largest of recovered T {temperature:.2e}, of the change {change:.2e}, '
              f'of |F| {norm:.2e}', flush=True)


def _main():
    kernels = '--kernels' in sys.argv
    if kernels:
        sys.argv.remove('--kernels')
    models = dict(MODELS)
    size = pop_option('size', 0, int)
    if size:
        models[f'stefan_2d_{size}'] = (size, 2, 8)
    if kernels and not profiler_harness.CHECK_ONLY:
        return compare_kernels(models)
    return profiler_harness.main('heat_phase_change', PARTS, __doc__,
                                 specs=lambda: {name: stefan_spec(*model) for name, model in models.items()})


if __name__ == '__main__':
    _main()
