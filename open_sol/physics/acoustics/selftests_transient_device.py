"""Self-tests of the device steps of pressure_acoustics_transient (transient_device) against the host steps they
reproduce: one small model with every boundary kind, a point source, an initial pressure, an obstacle and probes on
triangles (planar, axisymmetric) and tetrahedra, explicit and Newmark, stepped by one script on the cpu backend and on
the gpu backend. Registered by definition_transient."""
import numpy as np

from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks, no_runs, skip_without_cudss

# ---- the model: a 0.2 m x 0.1 m (x 0.1 m) box of air; x_lo and the z faces sound hard, x_hi rho c impedance, y_lo a
# moving wall, y_hi a driven pressure (its corner dofs are held and damped), a sound-soft rigid obstacle inside ----
ROUTE_KINDS = ('planar', 'axisymmetric', 'tetrahedra')
_SIZE = (0.2, 0.1, 0.1)                     # m
_RHO, _C = 1.2, 343.0
_OBSTACLE = ((0.12, 0.15), (0.04, 0.06))    # m, x and y range
_SOURCE = (0.052, 0.033, 0.041)             # m
_PROBES = ((0.03, 0.05, 0.05), (0.09, 0.021, 0.07), (0.18, 0.08, 0.02))   # m
_PULSE_WIDTH, _PULSE_DELAY = 1e-4, 2e-4     # s
_ELEMENT_CFL = 1.0                          # Newmark step in units of h / c

# ---- the comparison ----
_CELLS = {'planar': 40, 'axisymmetric': 40, 'tetrahedra': 12}   # along x
_CASES = tuple((kind, 'explicit', 1) for kind in ROUTE_KINDS) + (
    ('planar', 'newmark', 2), ('axisymmetric', 'newmark', 1), ('tetrahedra', 'newmark', 2))
_LONG_TICKS, _SHORT_TICKS = 70, 9           # hand-off chunks: 70 = 32 + 32 + 4 + 2 (the second 32 replays a graph)
_STATE_TOLERANCE = 1e-9    # of the peak: ~200 steps of the same float64 formulas in another order (and another factor)
_PROBE_TOLERANCE = 1e-6    # of the peak: float32 samples of both
_BALANCE_TOLERANCE = 1e-9   # acoustic_energy_balance residual (the discrete identity holds to round-off)


def route_physics(kind, cells, scheme, order, backend, back_end='cudss', on_device=True, time_step=None):
    """The model above, built, without the model layer (also the profiler's): kind of ROUTE_KINDS, `cells` cells along x
    (cubes, two triangles or six Kuhn tetrahedra each), the 'linear' back end of the newmark scheme, on_device False:
    the host steps on the gpu backend; time_step None: _ELEMENT_CFL h / c (newmark), the CFL step (explicit)."""
    from ...solvers.sparse_direct import SparseDirectSolver
    from .signals import Signal
    from .solver_transient_fem import PressureAcousticsTransientPhysics
    from .solver_transient_fem3d import PressureAcousticsTransientPhysics3D
    three_d = kind == 'tetrahedra'
    size = _SIZE[:3 if three_d else 2]
    spacing = _SIZE[0] / cells
    edges = [np.linspace(0.0, length, max(int(round(length / spacing)), 1) + 1) for length in size]
    if three_d:
        from ...fem.domain3d import TetrahedronDomain
        from ...fem.mesh3d import structured_box_mesh
        domain = TetrahedronDomain(structured_box_mesh(*edges), backend=backend)
    else:
        from ...fem.domain import TriangleDomain
        from ...fem.mesh import build_triangle_mesh
        nx, ny = len(edges[0]) - 1, len(edges[1]) - 1
        x, y = np.meshgrid(*edges)
        corner = (np.arange(ny)[:, None] * (nx + 1) + np.arange(nx)).ravel()
        triangles = np.concatenate([np.column_stack([corner, corner + 1, corner + nx + 2]),
                                    np.column_stack([corner, corner + nx + 2, corner + nx + 1])])
        domain = TriangleDomain(build_triangle_mesh(np.column_stack([x.ravel(), y.ravel()]), triangles,
                                                    window=(0.0, 0.0, *size)), backend=backend)
    linear = SparseDirectSolver(back_end, backend=backend) if scheme == 'newmark' else None
    options = {} if three_d else {'axisymmetric': kind == 'axisymmetric'}
    if time_step is None:
        time_step = _ELEMENT_CFL * spacing / _C if scheme == 'newmark' else 1.0
    physics = (PressureAcousticsTransientPhysics3D if three_d else PressureAcousticsTransientPhysics)(
        domain, order, linear, scheme=scheme, time_step=time_step, **options)
    physics._device_steps_allowed = on_device
    for name, value in (('rho', _RHO), ('sound_speed', _C)):
        domain.materials.assign(name, None, value)
    centroids = domain.host_centroids(clamp_to_physical=False)
    obstacle = np.ones(len(centroids), dtype=bool)
    for axis, (low, high) in enumerate(_OBSTACLE):
        obstacle &= (centroids[:, axis] > low) & (centroids[:, axis] < high)
    physics.add_obstacle(obstacle)
    pairs = physics._entity_pairs(np.arange(physics._n_entities()))
    physics.add_boundary(np.flatnonzero((pairs >= 0).all(axis=1) & (obstacle[pairs[:, 0]] != obstacle[pairs[:, 1]])),
                         'soft')
    physics.add_boundary('x_hi', 'impedance')
    physics.add_boundary('y_lo', 'motion', Signal('ricker', 1e-3, frequency=5e3, delay=_PULSE_DELAY))
    physics.add_boundary('y_hi', 'pressure', Signal('gaussian_pulse', 0.5, width=_PULSE_WIDTH, delay=_PULSE_DELAY))
    physics.add_point_source(_SOURCE[:len(size)], Signal('tone_burst', 1e-6, frequency=4e3, cycles=3.0))
    physics.add_initial_pressure(np.ones(len(centroids), dtype=bool),
                                 lambda points: 0.3 * np.exp(-((points[:, 0] - 0.06) / 0.02) ** 2))
    for point in _PROBES:
        physics.add_pressure_probe(point[:len(size)])
    physics.finalize()
    return physics


def _stepped(physics) -> dict:
    """The script of both routes: hand-off chunks, steps with sub-steps, a restored state, a changed step size, the
    energy balance, then a material change. Returns what the check compares."""
    dt = physics.dt_limit()
    _, t = physics.advance_ticks(_LONG_TICKS, 0.0, dt)
    for _ in range(4):
        physics.step(t, 2.5 * dt)   # three sub-steps
        t += 2.5 * dt
    saved = physics.solution_state()
    physics.step(t, dt)
    physics.restore_solution(saved)
    _, t = physics.advance_ticks(_SHORT_TICKS, t, dt)
    _, t = physics.advance_ticks(_SHORT_TICKS, t, 0.8 * dt)
    state = physics.solution_state()
    record, = physics.conservation_records()
    found = {name.lstrip('_'): state['arrays'][name] for name in ('_p', '_integral')}
    found['published'] = state['fields']['p']
    found['velocity'] = physics.fem_field('v_abs')[1].copy()
    probes = [probe.get_data() for probe, _, _ in physics.probes]
    found['probe times'] = np.concatenate([times for times, _ in probes])
    found['probes'] = np.concatenate([values for _, values in probes])
    terms = record['terms']
    found['tallies'] = np.array([terms[name] for name in (
        'load_work', 'held_reaction_work', 'damping_loss', 'step_change', 'energy_now')])
    centroids = physics.domain.host_centroids(clamp_to_physical=False)
    physics.domain.materials.assign('sound_speed', centroids[:, 0] < 0.5 * _SIZE[0], 0.9 * _C)
    physics.materials_changed(('sound_speed',))
    physics.advance_ticks(_SHORT_TICKS, t, 0.8 * dt)
    found['rebuilt'] = physics.fem_field('p')[1].copy()
    return {'found': found, 'balance': record['residual'], 'counters': physics.work_counters()}


def _check_routes(_):
    """Every case of _CASES on both backends (newmark: only with cuDSS)."""
    checks = SubChecks()
    skipped = skip_without_cudss()
    for kind, scheme, order in _CASES:
        if scheme == 'newmark' and skipped is not None:
            continue
        label = f'{kind} {scheme} P{order}'
        host = _stepped(route_physics(kind, _CELLS[kind], scheme, order, 'cpu', back_end='scipy_splu'))
        device = _stepped(route_physics(kind, _CELLS[kind], scheme, order, 'gpu'))
        for name, expected in host['found'].items():
            values = device['found'][name]
            if values.shape != expected.shape:
                checks.add(f'{label}: {name}', False, [list(values.shape), list(expected.shape)])
                continue
            tolerance = _PROBE_TOLERANCE if name in ('probes', 'published') else _STATE_TOLERANCE
            checks.add_error(f'{label}: {name}', np.abs(values - expected).max() / np.abs(expected).max(), tolerance)
        for route, run in (('cpu', host), ('gpu', device)):
            checks.add_error(f'{label}: {route} energy balance', run['balance'], _BALANCE_TOLERANCE)
        counters = device['counters']
        checks.add(f'{label}: gpu route', counters['device_substeps'] == counters['substeps'] > 0, counters)
        checks.add(f'{label}: cpu route', host['counters']['device_substeps'] == 0, host['counters'])
        if scheme == 'explicit':
            checks.add(f'{label}: step graphs', counters['step_graphs'] > 0, counters['step_graphs'])
    return checks.result(newmark_skipped=skipped is not None)


def _check_route_change(_):
    """A gpu run whose device steps are switched off half-way (state, tallies and probe rows change hands both ways)
    against an all-device one."""
    checks = SubChecks()
    schemes = (('explicit', 1),) if skip_without_cudss() is not None else (('explicit', 1), ('newmark', 2))
    for scheme, order in schemes:
        series, states, balances = [], [], []
        for mixed in (False, True):
            physics = route_physics('planar', _CELLS['planar'], scheme, order, 'gpu')
            dt, t = physics.dt_limit(), 0.0
            for on_device in (True, not mixed, True):
                physics._device_steps_allowed = on_device
                _, t = physics.advance_ticks(_SHORT_TICKS, t, dt)
            series.append(np.array([probe.get_data()[1] for probe, _, _ in physics.probes]))
            states.append(physics.fem_field('p')[1].copy())
            balances.append(physics.conservation_records()[0]['residual'])
            expected_steps = (2 if mixed else 3) * _SHORT_TICKS
            checks.add(f"{scheme} {'mixed' if mixed else 'device'} steps", physics.n_device_substeps == expected_steps,
                       physics.n_device_substeps)
        checks.add(f'{scheme} samples', series[0].shape == series[1].shape == (len(_PROBES), 3 * _SHORT_TICKS + 1),
                   [list(item.shape) for item in series])
        if series[0].shape == series[1].shape:
            checks.add_error(f'{scheme} probes', np.abs(series[1] - series[0]).max() / np.abs(series[0]).max(),
                             _PROBE_TOLERANCE)
        checks.add_error(f'{scheme} pressure', np.abs(states[1] - states[0]).max() / np.abs(states[0]).max(),
                         _STATE_TOLERANCE)
        checks.add_error(f'{scheme} energy balance', max(balances), _BALANCE_TOLERANCE)
    return checks.result()


TRANSIENT_DEVICE_SELFTEST_CASES = (
    SelfTestCase(
        name='pressure_acoustics_transient_cpu_gpu',
        label='Pressure acoustics transient: device steps (gpu) vs host steps (cpu)',
        description=('No study run: a 0.2 x 0.1 (x 0.1) m box of air with a rho c impedance, a vibrating wall, a '
                     'prescribed pressure, a sound-soft obstacle, a tone-burst point source, an initial pressure and '
                     'three probes, on triangles (planar, axisymmetric) and tetrahedra: the explicit scheme (P1) and '
                     'Newmark (planar and tetrahedra P2, axisymmetric P1; gpu: cuDSS, cpu: SuperLU; left out without '
                     'nvmath-python). One script on both backends: hand-off chunks, steps cut into sub-steps, a '
                     'restored solution state, a changed step size, then a changed sound speed. p, its time integral, '
                     f'the element velocity and the energy tallies within {_STATE_TOLERANCE:g} of their peaks, the '
                     f'float32 probe series and state field within {_PROBE_TOLERANCE:g}, the energy balance of both '
                     f'within {_BALANCE_TOLERANCE:g}; every gpu step taken by the device route.'),
        specs=no_runs, check=_check_routes, backends=('gpu',)),
    SelfTestCase(
        name='pressure_acoustics_transient_route_change',
        label='Pressure acoustics transient: a run changing between device and host steps',
        description=('No study run (gpu backend): the planar model of pressure_acoustics_transient_cpu_gpu stepped on '
                     'the device, on the host and on the device again against an all-device run, explicit and (with '
                     f'cuDSS) Newmark: p within {_STATE_TOLERANCE:g}, the probe series (device rows and host rows in '
                     f'one table) within {_PROBE_TOLERANCE:g} of the peak, the energy balance within '
                     f'{_BALANCE_TOLERANCE:g}.'),
        specs=no_runs, check=_check_route_change, backends=('gpu',)),
)
