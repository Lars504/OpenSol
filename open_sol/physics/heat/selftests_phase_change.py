"""Self-tests of the latent heat feature phase_change in transient heat on tensor meshes. heat_phase_change: run 'box':
an insulated box heated uniformly (no conduction), whose final temperature inverts the enthalpy exactly, H(T_end) =
H(T0) + Q t / rho, whatever the steps; run 'slab': a slab melting from a held face against the implicit-Euler enthalpy
finite-volume solution computed here by damped Newton (an independent algorithm for the same discrete equations); run
'slab_fluid': the same slab in heat_fluid. heat_phase_change_kernels: the fused kernels of the enthalpy Newton."""
import math

import numpy as np

from ...model.schema import TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import with_exact_cg
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, StudySpec)

HEAT_TYPE_NAME = 'heat'        # = definition.PHYSICS_TYPE_NAME (definition imports this module)
HEAT_FLUID_TYPE_NAME = 'heat_fluid'   # = definition_fluid.HEAT_FLUID_TYPE_NAME
PHYSICS_NAME = 'heat'
START_T = 290.0                # K, T0: solid
MELT_T = 300.0                 # K, T_pc
INTERVAL = 2.0                 # K, dT
LATENT = 1e5                   # J/kg
DENSITY = 1000.0               # kg/m^3
CAPACITY = 1000.0              # J/(kg K)
CONDUCTIVITY = 2.0             # W/(m K)
# run 'box': 2 x 2 cells, Q such that H(T_end) - H(T0) = cp 10.5 K + L alpha(300.5 K) after BOX_STEPS steps
BOX = 1e-4                     # m
BOX_STEP = 0.05                # s
BOX_STEPS = 20
BOX_ENERGY = CAPACITY * 10.5 + LATENT * 0.84375   # J/kg: alpha(300.5) = 0.84375 (s = 0.75)
# run 'slab': SLAB_CELLS along x (2 across), x_lo held at HOT_T, the rest insulated
SLAB_CELL = 1e-4               # m
SLAB_CELLS = 14
HOT_T = 320.0                  # K: Stefan number cp (T_hot - T_pc) / L = 0.2
SLAB_STEP = 0.02               # s
SLAB_STEPS = 20                # 0.4 s: the front ~0.5 mm in
PROBE_CELLS = (2, 5, 8)        # probe cell indices along x: liquid, near the front, solid
TOLERANCE = 2e-5               # of the rise: float32 T (~3e-5 K near 300 K) over rises of 10-30 K; Newton to 1e-6 dT
# run 'slab_fluid': the slab in heat_fluid, flow along y (across the front): T is uniform along y, so the convection
# rows (cell Peclet number 0.5) are in the operator and the residual but leave the slab solution as it is
FLUID_SPEED = 0.5 * CONDUCTIVITY / (DENSITY * CAPACITY * SLAB_CELL)   # m/s


def _fraction(temperature):
    """Liquid fraction (= phase_change.phase_fraction) of float64 numpy T."""
    s = np.clip((temperature - MELT_T) / INTERVAL + 0.5, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s), 6.0 * s * (1.0 - s) / INTERVAL


def _enthalpy(temperature):
    """H(T) - H(T0) per kg."""
    return CAPACITY * (temperature - START_T) + LATENT * (_fraction(temperature)[0] - _fraction(START_T)[0])


def _invert(energy):
    """T with _enthalpy(T) = energy (bisection: H is increasing)."""
    low, high = START_T + (energy - LATENT) / CAPACITY, START_T + energy / CAPACITY + 1.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        if _enthalpy(middle) < energy:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def _transient(time_step):
    return {'T0': START_T, 'time_mode': 'transient', 'time_step': time_step}


def _phase_feature():
    return FeatureSpec('melting', 'phase_change', ['all'], {'T_pc': MELT_T, 'dT': INTERVAL, 'L': LATENT})


def _material():
    return MaterialSpec('wax', properties={'k': CONDUCTIVITY, 'rho': DENSITY, 'cp': CAPACITY}, selection=['all'])


def _runs():
    power_density = DENSITY * BOX_ENERGY / (BOX_STEPS * BOX_STEP)
    box = with_exact_cg(ModelSpec(
        title='Self-test: uniformly heated box melting (enthalpy balance)',
        domain=DomainSpec(size_x=BOX, size_y=BOX), materials=[_material()],
        physics=[PhysicsSpec(PHYSICS_NAME, HEAT_TYPE_NAME, settings=_transient(BOX_STEP), features=[
            FeatureSpec('source', 'heat_source', ['all'], {'Q': power_density}), _phase_feature()])],
        mesh=MeshSpec(mode='uniform', dx=0.5 * BOX),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': BOX_STEPS * BOX_STEP}),
        derived_values=[DerivedValueSpec('T_mean', 'T', [], 'mean'),
                        DerivedValueSpec('fraction_mean', 'phase_indicator', [], 'mean')]))
    flow = FeatureSpec('flow', 'velocity', ['all'], {'u_x': 0.0, 'u_y': FLUID_SPEED, 'u_z': 0.0})
    return {'box': box, 'slab': with_exact_cg(_slab_spec(HEAT_TYPE_NAME)),
            'slab_fluid': _slab_spec(HEAT_FLUID_TYPE_NAME, (flow,))}   # solved by its own host SuperLU


def _slab_spec(physics_type, extra_features=()):
    """The melting slab in a heat or heat_fluid physics."""
    length = SLAB_CELLS * SLAB_CELL
    geometry = [GeometrySpec(f'probe_{cell}', 'point', {'x': (cell + 0.5) * SLAB_CELL, 'y': 0.5 * SLAB_CELL})
                for cell in PROBE_CELLS]
    features = [FeatureSpec('hot_wall', 'temperature', ['x_lo'], {'temperature': HOT_T}), _phase_feature()]
    features += [FeatureSpec(f'probe_{cell}', 'temperature_probe', [f'probe_{cell}']) for cell in PROBE_CELLS]
    features += extra_features
    return ModelSpec(
        title=f'Self-test: slab melting from a held face ({physics_type}, enthalpy finite volumes)',
        domain=DomainSpec(size_x=length, size_y=2.0 * SLAB_CELL), geometry=geometry, materials=[_material()],
        physics=[PhysicsSpec(PHYSICS_NAME, physics_type, settings=_transient(SLAB_STEP), features=features)],
        mesh=MeshSpec(mode='uniform', dx=SLAB_CELL),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': SLAB_STEPS * SLAB_STEP}),
        derived_values=[DerivedValueSpec('fraction_mean', 'phase_indicator', [], 'mean')])


def _slab_reference():
    """Cell T [K] after SLAB_STEPS implicit-Euler steps of rho dx (H(T) - H(T^n)) / dt + conduction = 0 per unit
    cross-section (x_lo face 2 k / dx to HOT_T), each step by Newton with backtracking on |F| to 1e-12 rho dx L / dt."""
    count = SLAB_CELLS
    conductance = CONDUCTIVITY / SLAB_CELL
    laplacian = np.zeros((count, count))
    lower = np.arange(count - 1)
    laplacian[lower, lower] += conductance
    laplacian[lower + 1, lower + 1] += conductance
    laplacian[lower, lower + 1] -= conductance
    laplacian[lower + 1, lower] -= conductance
    laplacian[0, 0] += 2.0 * conductance
    drive = np.zeros(count)
    drive[0] = 2.0 * conductance * HOT_T
    storage = DENSITY * SLAB_CELL / SLAB_STEP
    temperature = np.full(count, START_T)
    for _ in range(SLAB_STEPS):
        start_energy = _enthalpy(temperature)

        def residual(values, start_energy=start_energy):
            return storage * (_enthalpy(values) - start_energy) + laplacian @ values - drive

        current = temperature.copy()
        value = residual(current)
        for _ in range(200):
            if float(np.max(np.abs(value))) <= 1e-12 * storage * LATENT:
                break
            jacobian = laplacian + np.diag(storage * (CAPACITY + LATENT * _fraction(current)[1]))
            step = np.linalg.solve(jacobian, -value)
            scale, norm = 1.0, float(np.linalg.norm(value))
            while True:
                trial = current + scale * step
                trial_value = residual(trial)
                if float(np.linalg.norm(trial_value)) < norm or scale < 1e-6:
                    break
                scale *= 0.5
            current, value = trial, trial_value
        else:
            raise RuntimeError('heat_phase_change reference: Newton did not converge')
        temperature = current
    return temperature


def _check(results_by_name):
    """Box: T_end and the mean phase indicator against the exact enthalpy inversion; both slabs: the probes and the mean
    phase indicator against _slab_reference. error = the largest deviation / its scale (K over the rise, fraction
    over 1)."""
    errors, details = {}, {}
    box = results_by_name['box'].summary()['derived']
    expected_box = _invert(BOX_ENERGY)
    errors['box_T'] = abs(float(box['T_mean']) - expected_box) / (expected_box - START_T)
    errors['box_fraction'] = abs(float(box['fraction_mean']) - float(_fraction(expected_box)[0]))
    details['box'] = {'T_end_K': float(box['T_mean']), 'expected_K': expected_box,
                      'fraction': float(box['fraction_mean']), 'expected_fraction': float(_fraction(expected_box)[0])}
    reference = _slab_reference()
    expected_fraction = float(np.mean(_fraction(reference)[0]))
    for run in ('slab', 'slab_fluid'):
        slab_results = results_by_name[run]
        for cell in PROBE_CELLS:
            values = np.asarray(slab_results.result(PHYSICS_NAME, f'probe_{cell}')['values'], dtype=np.float64)
            measured = float(values[-1]) if values.size else math.nan
            errors[f'{run}_probe_{cell}'] = abs(measured - float(reference[cell])) / (HOT_T - START_T)
            details[f'{run}_probe_{cell}'] = {'measured_K': measured, 'expected_K': float(reference[cell])}
        fraction = float(slab_results.summary()['derived']['fraction_mean'])
        errors[f'{run}_fraction'] = abs(fraction - expected_fraction)
        details[f'{run}_fraction'] = {'measured': fraction, 'expected': expected_fraction}
    finite = all(math.isfinite(value) for value in errors.values())
    error = max(errors.values()) if finite else math.inf
    return {'measured': float(box['T_mean']), 'expected': expected_box, 'error': error, 'tolerance': TOLERANCE,
            'details': {'errors': errors, **details}}


# ---- heat_phase_change_kernels (cpu, gpu) ----
KERNEL_SEED = 11
KERNEL_WINDOW = (13, 60)          # 780 window cells: several 256-thread blocks per kernel and reduction
KERNEL_STEP = 0.02                # s
# relative to the largest value of each array: float64 round-off (cancellations of ~1e2 included) / float32 values
KERNEL_TOLERANCES = {'float64': 1e-10, 'float32': 1e-5}
INVERSION_TOLERANCE = 1e-11       # |H(T) - target| / L: the inversion stops at a step of 1e-13 dT
REFRESH_TOLERANCE = 1e-12         # float64 sums in another order
STEPS_TOLERANCE = 1e-6            # of the rise: the Newton stops at 1e-6 dT, CG at 1e-12
LOOP_STEPS = 6


def _host(array):
    from ...core.backend import to_host
    return np.array(to_host(array), dtype=np.float64)


def _kernel_outputs(checks, backend, precision):
    """{name: host float64 array} of two Newton iterates of phase_change.PhaseNewtonWork on random data (a full trial
    accepted, then one at half the step); the inversion, the norms and the refusal of rho = 0 are judged here."""
    import scipy.sparse

    from ...core.backend import cp
    from .phase_change import PhaseNewtonWork
    xp, dtype = np if backend == 'cpu' else cp, getattr(np, precision)
    rng = np.random.default_rng(KERNEL_SEED)
    n_window = KERNEL_WINDOW[0] * KERNEL_WINDOW[1]
    cells = np.sort(rng.permutation(n_window)[:600])
    centre = rng.choice((MELT_T, MELT_T + 5.0), cells.size)
    free = rng.uniform(size=cells.size) < 0.9
    phase = {'cells': xp.asarray(cells), 'grid_cells': xp.asarray(cells), 'centre': xp.asarray(centre),
             'width': xp.full(cells.size, INTERVAL), 'latent': xp.full(cells.size, LATENT)}
    work = PhaseNewtonWork(phase, xp.asarray(free), KERNEL_WINDOW, dtype, xp)
    unknown = xp.asarray(rng.uniform(0.0, 20.0, n_window).astype(dtype))   # solid, inside both intervals, liquid
    solutions = [xp.asarray(rng.uniform(-5.0, 25.0, n_window).astype(dtype)) for _ in range(2)]
    volume = xp.asarray(rng.uniform(0.5e-8, 1.5e-8, KERNEL_WINDOW).astype(dtype))
    density, specific_heat = (xp.asarray(rng.uniform(800.0, 1200.0, KERNEL_WINDOW).astype(np.float32))
                              for _ in range(2))
    fixed_values = xp.zeros(n_window, dtype=dtype)
    rhs = xp.asarray(rng.uniform(-1.0, 1.0, n_window).astype(dtype))
    bands = [rng.uniform(-1.0, 1.0, n_window - offset) for offset in (KERNEL_WINDOW[1], 1, 0, 1, KERNEL_WINDOW[1])]
    operator = scipy.sparse.diags(bands, (-KERNEL_WINDOW[1], -1, 0, 1, KERNEL_WINDOW[1]), format='csr').astype(dtype)
    if backend == 'gpu':
        from cupyx.scipy.sparse import csr_matrix
        operator = csr_matrix(operator)
    label, tolerance = f'{backend}_{precision}', KERNEL_TOLERANCES[precision]

    checks.add(f'{label}_start', work.start(unknown, volume, density, specific_heat, START_T, KERNEL_STEP))
    outputs = {name: _host(getattr(work, name)) for name in ('start_fraction', 'heat_capacity', 'mass',
                                                             'base_capacity')}
    for iterate, (solution, step_scale) in enumerate(zip(solutions, (1.0, 0.5))):
        work.linearise()
        work.direct(solution, fixed_values)
        work.residual(operator, rhs, corrected=False)
        start_residual = _host(operator @ work.shifted - rhs)
        work.store_start_norm()
        work.trial(step_scale, solution, fixed_values)
        work.residual(operator, rhs, corrected=True)
        change, norm, start_norm = work.read_trial()
        linear_residual = operator @ work.shifted - rhs
        work.residual_vector(linear_residual, corrected=True)
        _, vector_norm, _ = work.read_trial()
        target = _host(work.enthalpy) + step_scale * _host(work.enthalpy_step)
        recovered, start = _host(work.recovered), _host(work.start_temperature)

        def fraction(temperature):
            s = np.clip((temperature - centre[free]) / INTERVAL + 0.5, 0.0, 1.0)
            return s * s * (3.0 - 2.0 * s)
        reached = _host(work.heat_capacity) * (recovered - start) + LATENT * (fraction(recovered) - fraction(start))
        checks.add_error(f'{label}_inversion_{iterate}', np.max(np.abs(reached - target)) / LATENT,
                         INVERSION_TOLERANCE)
        expected_norm = np.linalg.norm(_host(linear_residual) + _host(work.correction))
        checks.add_relative(f'{label}_norm_{iterate}', norm, expected_norm, tolerance)
        checks.add_relative(f'{label}_vector_norm_{iterate}', vector_norm, expected_norm, tolerance)
        checks.add_relative(f'{label}_start_norm_{iterate}', start_norm, np.linalg.norm(start_residual), tolerance)
        checks.add_relative(f'{label}_change_{iterate}', change,
                            np.max(np.abs(recovered - _host(work.temperature))) / INTERVAL, tolerance)
        for name in ('previous', 'enthalpy', 'enthalpy_slope', 'latent_capacity', 'capacity', 'drive', 'drive_change',
                     'direction', 'enthalpy_step', 'recovered', 'shifted', 'correction'):
            outputs[f'{name}_{iterate}'] = _host(getattr(work, name))
        outputs[f'trial_{iterate}'] = _host(solution)
        work.accept(solution)
    density.reshape(-1)[int(cells[free][-1])] = 0.0
    checks.add(f'{label}_refuses_zero_density',
               not work.start(unknown, volume, density, specific_heat, START_T, KERNEL_STEP))
    return outputs


def _loop_rise(checks, backend, label, widths):
    """T - T0 (host window array) after LOOP_STEPS steps of a HeatPhysics script on a graded window: x_lo held at
    HOT_T, two phase changes, some of their cells held; the cells refreshed in place against refresh_capacity."""
    from .boundaries import BCSide, HeatBoundaryConfig
    from .selftests_backend import _fused_domain
    from .solver import HeatPhysics
    domain = _fused_domain(backend, widths)
    solver = HeatPhysics(domain, HeatBoundaryConfig(x_lo=BCSide('dirichlet', value=HOT_T)), T0=START_T, tol=1e-12,
                         time_mode='transient', time_step=SLAB_STEP)
    materials, xp = domain.materials, domain.xp
    for name, value in (('k_xx', CONDUCTIVITY), ('k_yy', CONDUCTIVITY), ('k_zz', CONDUCTIVITY), ('rho', DENSITY),
                        ('cp', CAPACITY)):
        getattr(materials, name)[...] = value
    shape = tuple(materials.shape)
    lower, upper, held = (np.zeros(shape, dtype=bool) for _ in range(3))
    lower[:, :3] = upper[:-1, 3:] = True   # the last column along x beyond y index 3 has no phase change
    held[2:4, 1:3] = True                  # held phase cells of the first feature
    solver.add_phase_change(xp.asarray(lower), MELT_T, INTERVAL, LATENT)
    solver.add_phase_change(xp.asarray(upper), MELT_T + 3.0, 2.0 * INTERVAL, 0.5 * LATENT)
    solver.add_fixed_temperature(xp.asarray(held), MELT_T - 5.0)
    for step in range(LOOP_STEPS):
        solver.step(step * SLAB_STEP, SLAB_STEP)
    checks.add(f'{backend}_{label}_converged', not solver.runtime_warnings and solver.phase_iterations >= LOOP_STEPS,
               value={'iterations': solver.phase_iterations, 'warnings': list(solver.runtime_warnings)})

    system = solver.system
    names = ('capacity_over_dt', 'inverse_diagonal', 'rhs_drive', 'rhs_offset')

    def stored():
        return {'solve_operator': _host(system.A_solve.data), **{name: _host(getattr(system, name)) for name in names}}
    in_place = stored()
    checks.add(f'{backend}_{label}_refreshed', system.refresh_capacity(solver._capacity_over_dt(SLAB_STEP)))
    for name, reference in stored().items():
        checks.add_error(f'{backend}_{label}_{name}', np.max(np.abs(in_place[name] - reference))
                         / np.max(np.abs(reference)), REFRESH_TOLERANCE)
    return _host(system.unknown2d)


def _check_kernels():
    """Sub-checks on the cpu (numpy twins) and, when a GPU is usable, on the gpu (kernels) and between the two."""
    from ...core.backend import gpu_available
    from ...model.selftest_helpers import SubChecks
    checks = SubChecks()
    backends = ('cpu', 'gpu') if gpu_available() else ('cpu',)
    for precision, tolerance in KERNEL_TOLERANCES.items():
        outputs = {backend: _kernel_outputs(checks, backend, precision) for backend in backends}
        for name, reference in outputs['cpu'].items() if 'gpu' in outputs else ():
            checks.add_error(f'gpu_cpu_{precision}_{name}', np.max(np.abs(outputs['gpu'][name] - reference))
                             / max(np.max(np.abs(reference)), 1e-300), tolerance)
    graded_x, graded_y = SLAB_CELL * 1.05 ** np.arange(12), SLAB_CELL * 0.95 ** np.arange(6)
    for label, widths in (('2d', (graded_x, graded_y)), ('3d', (graded_x[:8], graded_y, np.full(3, SLAB_CELL)))):
        rises = {backend: _loop_rise(checks, backend, label, widths) for backend in backends}
        if 'gpu' in rises:
            checks.add_error(f'gpu_cpu_{label}_rise', np.max(np.abs(rises['gpu'] - rises['cpu'])) / (HOT_T - START_T),
                             STEPS_TOLERANCE)
    return checks.result(backends=list(backends))


PHASE_CHANGE_SELFTEST_CASES = (
    SelfTestCase(
        name='heat_phase_change', label='Heat: latent heat of melting (enthalpy method)',
        description=('Transient heat with phase_change (T_pc = '
                     f'{MELT_T:g} K, dT = {INTERVAL:g} K, L = {LATENT:g} J/kg, rho = {DENSITY:g}, cp = {CAPACITY:g}, '
                     f'T0 = {START_T:g} K). Run box: an insulated {BOX * 1e6:g} um box, uniform Q for {BOX_STEPS} '
                     f'steps of {BOX_STEP:g} s: no conduction, so every enthalpy-conserving step gives '
                     'T_end = H^-1(H(T0) + '
                     'Q t / rho) exactly (300.5 K, liquid fraction 0.84375). Run slab: '
                     f'{SLAB_CELLS} cells of {SLAB_CELL * 1e6:g} um, x_lo held at {HOT_T:g} K, '
                     f'{SLAB_STEPS} steps of {SLAB_STEP:g} s, against the same implicit-Euler enthalpy finite volumes '
                     'solved by damped Newton in the check (probes at cells '
                     f'{", ".join(str(cell) for cell in PROBE_CELLS)} and the mean phase_indicator). Run slab_fluid: '
                     'the same slab in heat_fluid with a flow along y (uniform T along it, so the same reference), '
                     'which takes the line-search residual from its _linear_residual. error = the '
                     f'largest deviation over the rise (fractions absolute); tolerance {TOLERANCE:g}.'),
        specs=_runs, check=_check),
    SelfTestCase(
        name='heat_phase_change_kernels', label='Heat: phase-change Newton kernels (CPU, GPU)',
        description=('Scripted checks of the enthalpy Newton of phase_change on tensor grids, numpy twins on the cpu '
                     'and CUDA kernels on the gpu. phase_change.PhaseNewtonWork on random cells (an index list with '
                     'held cells left out, solid / transition / liquid starts, two transition temperatures) through '
                     'two iterates, trials at the full and the half step, float64 and float32 systems: H(recovered T) '
                     f'against the stepped enthalpy (tolerance {INVERSION_TOLERANCE:g} L), the residual norms and the '
                     'largest change against numpy sums, the refusal of rho = 0, and every output array gpu against '
                     f'cpu (tolerance {KERNEL_TOLERANCES["float64"]:g} float64, {KERNEL_TOLERANCES["float32"]:g} '
                     f'float32, of the largest value). HeatPhysics scripts of {LOOP_STEPS} steps on graded 2D and 3D '
                     'windows with two phase changes and held phase cells: converged, the operator, Jacobi diagonal, '
                     'C/dt and rhs terms left by DiffusionSystem.refresh_cells against a full refresh_capacity '
                     f'(tolerance {REFRESH_TOLERANCE:g}), and the rise gpu against cpu (tolerance '
                     f'{STEPS_TOLERANCE:g}). error = the number of failed sub-checks. The gpu half is skipped without '
                     'a usable GPU.'),
        specs=lambda: {}, check=lambda _results: _check_kernels(), backends=('cpu', 'gpu')),
)
