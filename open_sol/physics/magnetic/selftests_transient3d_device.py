"""Self-tests of the device Newton loop of magnetic_fields_transient_3d (transient_device3d.Transient3DDeviceNewton)
against the host evaluation it mirrors: force, energy, residual, search terms, tangent and solve at a given potential
for every law (degree 1 and 2), a stepped model with a voltage-driven coil, a bordered conductor and an external field
on both routes, and small models on the cpu and gpu backends (saturating curves, an external circuit). Registered by
definition_transient3d."""
import math

import numpy as np

from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks, no_runs, skip_without_cudss
from .selftests_transient3d import (_MAGNETIC, _RL_STEP, _SAT_TABLE_H, _saturation_flux, _saturation_spec,
                                    _series, _transient_coil_spec)

# ---- magnetic_transient_3d_device_evaluation (no run): one layer of cells along y per law ----
_EV_EDGES = ((0.0, 1.0, 2.2, 3.0, 4.1), (0.0, 1.0, 1.9, 3.1, 4.0, 5.2), (0.0, 0.8, 2.0, 3.0))   # mm, uneven cells
_EV_LAYERS = ('conductor', 'linear', 'saturation', 'table', 'second table')
_EV_SECOND_ROWS = [[50.0, 0.2], [400.0, 1.2]]   # H [A/m], B [T]
_EV_NODE_FLUX = float(_saturation_flux(_SAT_TABLE_H[1]))   # T, a node of the table: its points lie within KINK_BAND
_EV_PEAK = 6.0             # T, largest |B| of the random potential: past every table
_EV_FIELD = (0.2, -0.1, 0.3)   # T, external field (the held lift)
_EV_SCALE = 1e4            # 1/s, c0 / dt
_EV_TOLERANCE = 1e-11      # the same float64 formulas in another order, relative to the largest entry or term
_EV_SOLVE_TOLERANCE = 1e-10   # backward error |K x - b| / (|K|_max |x| + |b|) of the refreshed real factor


def _box_physics(edges, order, **settings):
    """An unfinished model on the Kuhn tetrahedra of these edges [mm] on the gpu backend with a cuDSS factor, and the
    (n, 3) cell indices of its elements."""
    from ...fem.domain3d import TetrahedronDomain
    from ...fem.mesh3d import structured_box_mesh
    from ...solvers.sparse_direct import SparseDirectSolver
    from .materials import OPTIONAL_MAGNETIC_TRANSIENT_3D_SCHEMA
    from .solver_transient_fem3d import MagneticTransientFEMPhysics3D
    edges = [1e-3 * np.asarray(values) for values in edges]
    domain = TetrahedronDomain(structured_box_mesh(*edges), backend='gpu')
    physics = MagneticTransientFEMPhysics3D(domain, discretization=order,
                                            host_solver=SparseDirectSolver('cudss', backend='gpu'), **settings)
    domain.materials.add_properties(dict.fromkeys(OPTIONAL_MAGNETIC_TRANSIENT_3D_SCHEMA, 0.0))
    centroids = domain.host_centroids(clamp_to_physical=False)
    cells = np.stack([np.searchsorted(values, centroids[:, axis]) - 1 for axis, values in enumerate(edges)], axis=1)
    return physics, cells


def _assign(physics, mask, permeability=1.0, sigma=0.0, polarization=0.0) -> None:
    materials = physics.domain.materials
    for axis in ('xx', 'yy', 'zz'):
        materials.assign(f'mu_dc_{axis}', mask, permeability)
        materials.assign(f'sigma_dc_{axis}', mask, sigma)
    materials.assign('saturation_polarization', mask, polarization)


def _layer_physics(order):
    """The layer model, built (no step): a current-driven conductor layer along x, linear iron, a J_s steel and two
    bh_curve layers in an external field."""
    physics, cells = _box_physics(_EV_EDGES, order, time_step=1e-4)
    masks = {name: cells[:, 1] == index for index, name in enumerate(_EV_LAYERS)}
    _assign(physics, masks['conductor'], sigma=5e6)
    _assign(physics, masks['linear'], permeability=50.0)
    _assign(physics, masks['saturation'], permeability=1000.0, sigma=1e6, polarization=2.0)
    physics.add_bh_curve(masks['table'], [(field, float(_saturation_flux(field))) for field in _SAT_TABLE_H])
    physics.add_bh_curve(masks['second table'], _EV_SECOND_ROWS)
    physics.add_solid_conductor('bar', masks['conductor'], drive='current', amplitude=10.0)
    physics.add_external_field('field', _EV_FIELD)
    physics.finalize()
    physics._step_lift = physics._lift(0.0)
    return physics


def _scaled_difference(values, expected) -> float:
    return float(np.abs(np.asarray(values) - expected).max() / np.abs(expected).max())


def evaluation_differences(physics, state, scale) -> dict:
    """{quantity: largest difference of transient_device3d from the host route} of a built gpu model at the unknowns
    `state` (free dofs and border rows; the held dofs at physics._step_lift), the loads and the search direction sines
    of the size of the force and of `state`; relative to the quantity's largest entry, for residuals and dot products
    to the sum of the absolute terms. 'solve_backward_error': the device factor's solution against the host
    operator."""
    import cupy as cp
    from .transient_device3d import (CROSS_ENERGY, DIRECTION_ENERGY, ENERGY, INTERNAL, LOAD_RATE, LOAD_WORK, LOADS,
                                     PEAK_SQUARED, RESIDUAL, SLOPE, STATE_ENERGY, Transient3DDeviceNewton)
    free = physics._free
    phase = np.arange(state.size)
    direction = float(np.abs(state).max()) * np.sin(2.0 + phase)
    force, energy, tangents, peak = physics._nonlinear_terms(physics._full(state), tangents=True)
    load = float(np.abs(force).max()) * np.sin(1.0 + phase)
    constant_data, constant = physics._constant_operator(scale)
    internal = np.concatenate((force[free], np.zeros(state.size - free.size)))
    product, direction_product = constant @ state, constant @ direction
    absolute = abs(constant)
    size = absolute @ np.abs(state)   # what the products cancel from
    residual = internal + product - load
    residual_size = np.abs(internal) + size + np.abs(load)
    device = Transient3DDeviceNewton(physics)
    try:
        current = device.begin_step(state, load, scale)
        terms = cp.asnumpy(device._start_terms)
        found = {'force': _scaled_difference(cp.asnumpy(current.force), force),
                 'energy': abs(terms[ENERGY] - energy) / energy,
                 'flux_peak': abs(math.sqrt(terms[PEAK_SQUARED]) - peak) / peak,
                 'constant_product': float(np.abs(cp.asnumpy(current.constant_product) - product).max() / size.max()),
                 'residual': abs(terms[RESIDUAL] - np.abs(residual).max()) / residual_size.max(),
                 'loads': abs(terms[LOADS] - np.abs(load).max()) / np.abs(load).max(),
                 'internal': abs(terms[INTERNAL] - np.abs(internal).max()) / np.abs(force).max()}
        device._direction[...] = cp.asarray(direction)
        device.direction_terms(current)
        search = cp.asnumpy(device._search_terms)
        direction_size = np.abs(direction) @ (absolute @ np.abs(direction))
        for name, index, value, scale_of in (
                ('slope', SLOPE, residual @ direction, residual_size @ np.abs(direction)),
                ('state_energy', STATE_ENERGY, state @ product, np.abs(state) @ size),
                ('load_work', LOAD_WORK, load @ state, np.abs(load) @ np.abs(state)),
                ('cross_energy', CROSS_ENERGY, direction @ product, np.abs(direction) @ size),
                ('direction_energy', DIRECTION_ENERGY, direction @ direction_product, direction_size),
                ('load_rate', LOAD_RATE, load @ direction, np.abs(load) @ np.abs(direction))):
            found[name] = float(abs(search[index] - value) / scale_of)
        direction_peak = physics._flux_peak(physics._full(direction, lift=False))
        found['direction_peak'] = abs(math.sqrt(float(device._direction_peak[0])) - direction_peak) / direction_peak
        trial = device._iterates[1]
        device._move(trial, current, 0.5)
        trial_energy = physics._nonlinear_terms(physics._full(state + 0.5 * direction), forces=False)[1]
        found['trial_energy'] = abs(device.energy(trial) - trial_energy) / trial_energy
        device.tangent(current)
        operator = device._tangent.matrix.get()
        expected = physics._tangent_operator(constant_data, tangents, scale)
        found['tangent'] = float(abs(operator - expected).max() / abs(expected).max())
        device.factorize()
        solution = device.solve_host(load)
        found['solve_backward_error'] = float(np.linalg.norm(expected @ solution - load) / (
            abs(expected).max() * np.linalg.norm(solution) + np.linalg.norm(load)))
    finally:
        device.release()
    return found


def random_state(physics, peak) -> np.ndarray:
    """Unknowns of a random potential whose largest |B| over the saturating elements is `peak` [T] without the lift
    (border unknowns of the potential's size: both are Wb)."""
    state = np.random.default_rng(5).normal(size=physics._free.size + len(physics._bordered))
    return state * peak / physics._flux_peak(physics._full(state, lift=False))


def _check_evaluation(_):
    """evaluation_differences per degree at a random potential (past every table) and in a uniform field on a table
    node."""
    skipped = skip_without_cudss()
    if skipped is not None:
        return skipped
    checks = SubChecks()
    for order in ('linear', 'quadratic'):
        physics = _layer_physics(order)
        states = {'random': (random_state(physics, _EV_PEAK), physics._step_lift)}
        uniform = physics._applied_potential_dofs(_EV_NODE_FLUX * np.array([1.0, 2.0, 2.0]) / 3.0)
        held = np.zeros_like(uniform)
        held[physics._lift_rows] = uniform[physics._lift_rows]
        states['table_node'] = (np.concatenate((uniform[physics._free], [float(np.abs(uniform).max())])), held)
        for label, (state, lift) in states.items():
            physics._step_lift = lift
            for name, error in evaluation_differences(physics, state, _EV_SCALE).items():
                checks.add_error(f'{order}_{label}_{name}', error,
                                 _EV_SOLVE_TOLERANCE if name == 'solve_backward_error' else _EV_TOLERANCE)
    return checks.result()


# ---- magnetic_transient_3d_device_routes (no run): a voltage-driven coil on a saturating core beside a current-driven
# bar in a growing external field ----
_RT_CELLS = (7, 7, 6)            # Kuhn cubes of 1 mm
_RT_RING, _RT_CORE, _RT_LAYERS = (2, 4), 3, (1, 4)   # x / y cells of the winding ring, of the core; their z cells
_RT_BAR = (5, (2, 3))            # y cell and z cells of the bar along x
_RT_POLARIZATION = 0.5           # T
_RT_FIELD = (0.0, 0.0, 0.8)      # T, external field: takes the core past J_s
_RT_STEP, _RT_STEPS = 1e-5, 6    # s: a quarter period of the external field
_RT_NEWTON = 1e-10               # nonlinear_tolerance
_RT_TOLERANCE = 1e-7   # both routes stop at a flux change of _RT_NEWTON (the last steps converge superlinearly)


def _stepped_physics(on_device):
    """The stepped model on the gpu backend; on_device False: the host evaluation on the same cuDSS back end."""
    physics, cells = _box_physics([np.arange(count + 1.0) for count in _RT_CELLS], 'linear', time_step=_RT_STEP,
                                  nonlinear_tolerance=_RT_NEWTON, nonlinear_max_iterations=100)
    layers = (cells[:, 2] >= _RT_LAYERS[0]) & (cells[:, 2] <= _RT_LAYERS[1])
    core = layers & (cells[:, 0] == _RT_CORE) & (cells[:, 1] == _RT_CORE)
    ring = layers & ~core & ((cells[:, :2] >= _RT_RING[0]) & (cells[:, :2] <= _RT_RING[1])).all(axis=1)
    bar = (cells[:, 1] == _RT_BAR[0]) & np.isin(cells[:, 2], _RT_BAR[1])
    _assign(physics, core, permeability=1000.0, polarization=_RT_POLARIZATION)
    _assign(physics, ring | bar, sigma=5.8e7)
    physics.add_coil('coil', ring, 'z', 20, amplitude=0.2, drive='voltage')
    physics.add_solid_conductor('bar', bar, drive='current', amplitude=50.0)
    physics.add_external_field('field', _RT_FIELD, waveform='sine', frequency=0.25 / (_RT_STEPS * _RT_STEP))
    physics._device_newton_allowed = on_device
    physics.finalize()
    history = []
    for step in range(_RT_STEPS):
        physics.step(step * _RT_STEP, _RT_STEP)
        history.append([physics.coils[0].current, physics.conductors[0].voltage])
    return physics, np.array(history)


def _check_routes(_):
    """Coil current, bar voltage, element B and the energies of the run on the device loop against the host evaluation;
    a rebuild of the unchanged structure keeps the device data (and the factor's plan)."""
    skipped = skip_without_cudss()
    if skipped is not None:
        return skipped
    (physics, history), (reference, expected) = _stepped_physics(True), _stepped_physics(False)
    checks = SubChecks()
    counters, reference_counters = physics.work_counters(), reference.work_counters()
    checks.add('device_route', counters['device_newton_iterations'] == counters['newton_iterations'] > 0, counters)
    checks.add('host_route', reference_counters['device_newton_iterations'] == 0, reference_counters)
    for position, name in enumerate(('coil_current', 'bar_voltage')):
        checks.add_error(name, _scaled_difference(history[:, position], expected[:, position]), _RT_TOLERANCE)
    flux, expected_flux = (np.stack([item._element_values[f'B_{axis}'] for axis in 'xyz'])
                           for item in (physics, reference))
    checks.add_error('element_flux', _scaled_difference(flux, expected_flux), _RT_TOLERANCE)
    checks.add_bound('saturated', reference._flux_peak(reference.values), _RT_POLARIZATION, at_least=True)
    energies, expected_energies = physics.scalars(), reference.scalars()
    size = max(abs(expected_energies[name]) for name in ('input_energy', 'energy', 'eddy_energy'))
    for name in ('input_energy', 'energy', 'eddy_energy', 'numerical_dissipation', 'energy_balance_error'):
        checks.add_error(name, abs(energies[name] - expected_energies[name]) / size, _RT_TOLERANCE)
    checks.add_error('energy_balance', abs(energies['energy_balance_error']) / size, _RT_TOLERANCE)
    device = physics._newton_device
    physics._build()
    checks.add('kept_on_rebuild', device is not None and physics._newton_device is device)
    physics._drop_device_newton()
    return checks.result()


# ---- magnetic_transient_3d_device_cpu_gpu ----
_RN_POLARIZATION, _RN_STEPS = 0.1, 15   # T, J_s of the coil's core; steps of the circuit run
_RN_TOLERANCE = 1e-7


def _circuit_spec():
    """The coil of magnetic_transient_3d_rl_circuit on a saturating core, its first _RN_STEPS steps."""
    spec = _transient_coil_spec('linear', 'circuit')
    spec.materials[0].properties['saturation_polarization'] = _RN_POLARIZATION
    spec.study.settings['duration'] = _RN_STEPS * _RL_STEP
    spec.physics[0].settings['nonlinear_tolerance'] = _RT_NEWTON
    return spec


_RN_SPECS = {'circuit': _circuit_spec, 'polarization': lambda: _saturation_spec('polarization'),
             'bh_curve': lambda: _saturation_spec('bh_curve')}


def _run_specs():
    specs = {}
    for name, build in _RN_SPECS.items():
        for backend in ('cpu', 'gpu'):
            spec = build()
            spec.solver_defaults.backend = backend
            specs[f'{name}_{backend}'] = spec
    return specs


def _run_series(name, results) -> np.ndarray:
    if name == 'circuit':
        return np.array([float(value) for value in results.result(_MAGNETIC, 'circuit')['current_R1']])
    return _series(results, 'centre_B')[1]


def _check_runs(results_by_name):
    """Per model the series (circuit current, centre B_x) of the gpu run against the cpu one."""
    checks = SubChecks()
    on_device = skip_without_cudss() is None   # else Automatic is host SuperLU: the host route on both backends
    for name in _RN_SPECS:
        gpu, cpu = results_by_name[f'{name}_gpu'], results_by_name[f'{name}_cpu']
        series, expected = _run_series(name, gpu), _run_series(name, cpu)
        checks.add(f'{name}_steps', series.size == expected.size > 1, series.size)
        if series.size == expected.size:
            checks.add_error(name, _scaled_difference(series, expected), _RN_TOLERANCE)
        counters = gpu.summary()['solvers'][_MAGNETIC]['counters']
        device_only = counters['device_newton_iterations'] == counters['newton_iterations']
        checks.add(f'{name}_route', device_only == on_device, counters)
    return checks.result()


TRANSIENT_3D_DEVICE_CASES = (
    SelfTestCase(
        name='magnetic_transient_3d_device_evaluation',
        label='Magnetic fields transient 3D: element kernels of the device Newton loop vs the host evaluation',
        description=('No run (needs cuDSS): 4 x 5 x 3 uneven cells of Kuhn tetrahedra with one layer each of a '
                     'current-driven conductor, linear iron, a saturation_polarization steel and two bh_curves in an '
                     'external field, linear and quadratic edge elements, at a random potential (|B| to '
                     f'{_EV_PEAK:g} T) and in a uniform field on a bh_curve node (slope jump): force, energies, peak '
                     '|B|, residual, line-search terms and the bordered tangent operator of transient_device3d '
                     f'against _nonlinear_terms / _tangent_operator ({_EV_TOLERANCE:g} of the largest entry or term: '
                     'the same float64 formulas in another order); the cuDSS factor against the host operator '
                     f'(backward error {_EV_SOLVE_TOLERANCE:g}).'),
        specs=no_runs, check=_check_evaluation, backends=('gpu',)),
    SelfTestCase(
        name='magnetic_transient_3d_device_routes',
        label='Magnetic fields transient 3D: device Newton loop vs the host evaluation',
        description=(f'No run (needs cuDSS): {" x ".join(str(count) for count in _RT_CELLS)} Kuhn cubes of 1 mm with '
                     f'a voltage-driven coil on a saturating core (J_s {_RT_POLARIZATION:g} T), a current-driven bar '
                     f'and an external field growing to {_RT_FIELD[2]:g} T, {_RT_STEPS} BDF2 steps on the gpu backend: '
                     'coil current, bar voltage, element B and energies of the two routes and the energy balance '
                     f'within {_RT_TOLERANCE:g} (Newton tolerance {_RT_NEWTON:g}); the device data kept by a rebuild '
                     'of the same structure.'),
        specs=no_runs, check=_check_routes, backends=('gpu',)),
    SelfTestCase(
        name='magnetic_transient_3d_device_cpu_gpu',
        label='Magnetic fields transient 3D: saturating runs, gpu against cpu backend',
        description=('Runs on both backends (gpu with cuDSS: the device Newton loop; cpu: the host evaluation): the '
                     f'circuit coil of magnetic_transient_3d_rl_circuit on a saturating core (J_s '
                     f'{_RN_POLARIZATION:g} T, {_RN_STEPS} steps, circuit current) and the two iron layers of '
                     'magnetic_transient_3d_saturation (centre B_x): every step within '
                     f'{_RN_TOLERANCE:g} of the largest value (Newton tolerance {_RT_NEWTON:g}).'),
        specs=_run_specs, check=_check_runs, backends=('cpu', 'gpu')),
)
