"""Self-tests of the device Newton loop of magnetic_fields_transient (transient_device.TransientDeviceNewton) against
the host evaluation it mirrors: the force, element fields, tangent, residual norm and solve at given nodal A for every
law (planar and axisymmetric), a stepped dynamic rotor with a bordered conductor on both routes, and small models on the
cpu and gpu backends (saturating curves, Jiles-Atherton, an external circuit beside a periodic condition). Registered by
definition_transient."""
import math

import numpy as np

from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks, no_runs, skip_without_cudss
from ...model.spec import FeatureSpec, GeometrySpec, MaterialSpec
from .selftests_transient import (_JA_FREQUENCY, _JA_HYSTERETIC, _PHYSICS, _ROT_CENTRE, _ROT_RADII, _ROT_THICKNESS,
                                  _SAT_ROWS, _ja_spec, _saturation_spec, _spec)
from .selftests_transient_motion import (_CB_ANGLE, _CB_CURRENT, _CB_DAMPING, _CB_INERTIA, _CB_LOAD, _CB_REMANENCE,
                                         _CB_RINGS, _CB_SIGMA, _CB_SPEED, _CB_STEP, _polar_mesh)

# ---- magnetic_transient_device_evaluation (no run): one strip of elements per law ----
_EV_CELLS, _EV_CELL = (12, 14), 1e-3         # cells per axis (split in 2 triangles, inner nodes shifted), m
# two rows of cells each, from y = 0
_EV_STRIPS = ('conductor', 'linear magnet', 'saturation', 'table', 'second table', 'hysteretic', 'magnet')
_EV_SECOND_ROWS = [[0.0, 0.0], [50.0, 0.2], [400.0, 1.2]]   # H [A/m], B [T]
_EV_NODE_FLUX = 1.0                          # T, a node of _SAT_ROWS: every point within KINK_BAND of the slope jump
_EV_SCALE = 1e4                              # 1/s, c0 / dt
_EV_TOLERANCE = 1e-11    # the same float64 formulas in another order, relative to the largest entry
_EV_SOLVE_TOLERANCE = 1e-10   # backward error |K x - b| / (|K|_max |x| + |b|) of the refreshed real factor


def _strip_mesh():
    """Uniform cells over (0, 0) - _EV_CELLS x _EV_CELL, each split along a diagonal, the inner nodes shifted by up to a
    fifth of a cell."""
    from ...fem.mesh import build_triangle_mesh
    nx, ny = _EV_CELLS
    x, y = np.meshgrid(np.arange(nx + 1.0), np.arange(ny + 1.0))
    shift = np.random.default_rng(3).uniform(-0.2, 0.2, size=(2, ny + 1, nx + 1))
    shift[:, [0, -1], :] = 0.0
    shift[:, :, [0, -1]] = 0.0
    points = _EV_CELL * np.column_stack([(x + shift[0]).ravel(), (y + shift[1]).ravel()])
    corner = (np.arange(ny)[:, None] * (nx + 1) + np.arange(nx)).ravel()
    triangles = np.concatenate([np.column_stack([corner, corner + 1, corner + nx + 2]),
                                np.column_stack([corner, corner + nx + 2, corner + nx + 1])])
    return build_triangle_mesh(points, triangles, window=(0.0, 0.0, nx * _EV_CELL, ny * _EV_CELL))


def _strip_physics(axisymmetric):
    """The strip model on the gpu backend with a cuDSS factor, built (no step)."""
    from ...fem.domain import TriangleDomain
    from ...solvers.sparse_direct import SparseDirectSolver
    from .materials import OPTIONAL_MAGNETIC_TRANSIENT_SCHEMA
    from .solver_transient_fem import MagneticTransientFEMPhysics
    domain = TriangleDomain(_strip_mesh(), backend='gpu')
    physics = MagneticTransientFEMPhysics(domain, 1e-4, axisymmetric=axisymmetric,
                                          host_solver=SparseDirectSolver('cudss', backend='gpu'))
    centroids = domain.host_centroids(clamp_to_physical=False)
    # by element order (_strip_mesh): the shifted nodes move the centroids
    strip = np.tile(np.repeat(np.arange(_EV_CELLS[1]) // 2, _EV_CELLS[0]), 2)
    masks = {name: strip == index for index, name in enumerate(_EV_STRIPS)}
    materials = domain.materials
    materials.add_properties(dict.fromkeys(OPTIONAL_MAGNETIC_TRANSIENT_SCHEMA, 0.0))
    for strip_name, properties in (
            ('conductor', {'sigma_dc_xx': 5e6, 'sigma_dc_yy': 5e6}),
            ('linear magnet', {'mu_dc_xx': 50.0, 'mu_dc_yy': 20.0, 'remanence_x': 0.3, 'remanence_y': 0.1}),
            ('saturation', {'mu_dc_xx': 1000.0, 'mu_dc_yy': 1000.0, 'saturation_polarization': 2.0,
                            'sigma_dc_xx': 1e6, 'sigma_dc_yy': 1e6}),
            ('hysteretic', {**_JA_HYSTERETIC, 'remanence_x': 0.2}),
            ('magnet', {'mu_dc_xx': 1.05, 'mu_dc_yy': 1.05, 'remanence_x': 1.2, 'magnet_coercivity': 5e5,
                        'magnet_knee_width': 5e4})):
        for name, value in properties.items():
            materials.assign(name, masks[strip_name], value)
    physics.add_bh_curve(masks['table'], _SAT_ROWS)
    physics.add_bh_curve(masks['second table'], _EV_SECOND_ROWS)
    # off the axis r = 0 of the axisymmetric form
    physics.add_solid_conductor('bar', masks['conductor'] & (centroids[:, 0] > 3.0 * _EV_CELL), drive='current',
                                current=10.0)
    physics.finalize()
    return physics


def _scaled_difference(values, expected) -> float:
    return float(np.abs(values - expected).max() / np.abs(expected).max())


def evaluation_differences(physics, values, border, scale) -> dict:
    """{quantity: largest difference of transient_device from the host route relative to the quantity's largest entry}
    of a built gpu model at nodal A `values` and border unknowns `border` (every free dof loaded by a sine): force,
    element fields, means, energies, tangent and operator entries, residual norm and floor; 'solve_backward_error': the
    device factor's solution against the host operator."""
    import cupy as cp
    from scipy.sparse import csr_matrix
    from .transient_device import TransientDeviceNewton
    device = TransientDeviceNewton(physics)
    try:
        state = device.evaluate(cp.asarray(values), cp.asarray(border), scale)
        published, host = device.publish(state), physics._constitutive(values)
        found = {name: _scaled_difference(getattr(published, name), getattr(host, name))
                 for name in ('force', 'flux', 'field', 'mean_flux', 'mean_field', 'energy')}
        if host.magnet_along is not None:
            found['magnet_along'] = _scaled_difference(published.magnet_along, host.magnet_along)
        data = device.tangent(state, scale)
        pattern = device.pattern.host
        operator = csr_matrix((cp.asnumpy(data), pattern.indices, pattern.indptr), shape=(pattern.n, pattern.n))
        expected = physics._tangent_matrix(host, scale)
        found['tangent'] = float(abs(operator - expected).max() / abs(expected).max())
        load = np.abs(host.force).max() * np.sin(1.0 + np.arange(values.size))
        history, border_rhs = 0.5 * load[::-1], np.linspace(1.0, 2.0, len(border))
        norm, floor = physics._residual_norm(host, values, border, scale, history, load, border_rhs, None)
        free = physics._free
        constant_floor = float(np.linalg.norm(history[free]) + np.linalg.norm(load[free]) + np.linalg.norm(border_rhs))
        terms = cp.asnumpy(device._norm_terms(state, cp.asarray(history + load), scale))
        device_norm, device_floor = device._norm(state, terms, scale, border_rhs, constant_floor)
        found['residual_norm'] = abs(device_norm - norm) / norm
        found['residual_floor'] = abs(device_floor - floor) / floor
        device.factorize(data, scale)
        matrix = physics._free_block(expected, scale)
        rhs = np.concatenate((physics._restrict(load[free]), border_rhs))
        solution = device.solve_host(rhs)
        found['solve_backward_error'] = float(np.linalg.norm(matrix @ solution - rhs) / (
            abs(matrix).max() * np.linalg.norm(solution) + np.linalg.norm(rhs)))
    finally:
        device.release()
    return found


def _check_evaluation(_):
    """evaluation_differences per geometry at a random A (|B| to a few T: past every table) and in a uniform field on a
    table node."""
    skipped = skip_without_cudss()
    if skipped is not None:
        return skipped
    checks = SubChecks()
    for axisymmetric in (False, True):
        physics = _strip_physics(axisymmetric)
        points = physics.dofs.dof_points()
        # B = (dA/dy, -dA/dx) planar; B_z = dA/dr + A / r axisymmetric
        uniform = _EV_NODE_FLUX * (0.5 * points[:, 0] if axisymmetric else points[:, 1])
        fields = {'random': np.random.default_rng(5).normal(scale=0.7 * _EV_CELL, size=physics.dofs.n_dofs),
                  'table_node': uniform}
        for label, values in fields.items():
            for name, error in evaluation_differences(physics, values, np.array([0.3]), _EV_SCALE).items():
                checks.add_error(f"{'axisymmetric' if axisymmetric else 'planar'}_{label}_{name}", error,
                                 _EV_SOLVE_TOLERANCE if name == 'solve_backward_error' else _EV_TOLERANCE)
    return checks.result()


# ---- magnetic_transient_device_rotor (no run): the polar machine of magnetic_transient_condensed_band with a
# saturating stator ring ----
_RO_STEPS, _RO_NEWTON = 8, 1e-10
_RO_MU, _RO_POLARIZATION = 1000.0, 0.3   # initial mu_dc, J_s [T] of the stator ring
_RO_TOLERANCE = 1e-6      # both routes stop at a Newton change of _RO_NEWTON inside the same secant loop of the angle
_RO_ENERGY_TOLERANCE = 1e-7   # energy balance: exact up to the Newton residual


def _rotor_physics(on_device):
    """The stepped model on the gpu backend; on_device False: the host evaluation on the same cuDSS back end."""
    from ...fem.domain import TriangleDomain
    from ...solvers.sparse_direct import SparseDirectSolver
    from .materials import REMANENCE_ARRAYS, SATURATION_ARRAY
    from .solver_transient_fem import MagneticTransientFEMPhysics
    domain = TriangleDomain(_polar_mesh(), backend='gpu')
    physics = MagneticTransientFEMPhysics(domain, _CB_STEP, thickness=_ROT_THICKNESS, nonlinear_tolerance=_RO_NEWTON,
                                          nonlinear_max_iterations=100,
                                          host_solver=SparseDirectSolver('cudss', backend='gpu'))
    offset = domain.host_centroids(clamp_to_physical=False) - np.array(_ROT_CENTRE)
    radius, angle = np.hypot(offset[:, 0], offset[:, 1]), np.arctan2(offset[:, 1], offset[:, 0])
    stator_ring = radius > _CB_RINGS[4]
    bars = (((radius > _CB_RINGS[0]) & (radius < _CB_RINGS[1])) | stator_ring) & (angle > 0.0) & (angle < 0.5 * math.pi)
    domain.materials.add_properties(dict.fromkeys((*REMANENCE_ARRAYS, SATURATION_ARRAY), 0.0))
    domain.materials.assign('remanence_x', radius < _CB_RINGS[0], _CB_REMANENCE)
    domain.materials.assign(SATURATION_ARRAY, stator_ring, _RO_POLARIZATION)
    for axis in ('xx', 'yy'):
        domain.materials.assign(f'mu_dc_{axis}', stator_ring, _RO_MU)
        domain.materials.assign(f'sigma_dc_{axis}', bars, _CB_SIGMA)
    physics.add_solid_conductor('bars', bars, drive='current', current=_CB_CURRENT, waveform='constant')
    physics.add_moving_band('band', _ROT_CENTRE, *_ROT_RADII, speed_rpm=_CB_SPEED, initial_angle=_CB_ANGLE,
                            motion='dynamic', inertia=_CB_INERTIA, damping=_CB_DAMPING,
                            load=lambda time, omega, theta: _CB_LOAD)
    physics._device_newton_allowed = on_device
    physics.finalize()
    for step in range(_RO_STEPS):
        physics.step(step * _CB_STEP, _CB_STEP)
    return physics


def _check_rotor_routes(_):
    """Angles, torques, nodal A and energies of the run on the device loop against the host evaluation; a rebuild of the
    unchanged structure keeps the device data (and the factor's plan)."""
    skipped = skip_without_cudss()
    if skipped is not None:
        return skipped
    physics, reference = _rotor_physics(True), _rotor_physics(False)
    checks = SubChecks()
    counters, reference_counters = physics.work_counters(), reference.work_counters()
    checks.add('device_route', counters['device_newton_iterations'] == counters['newton_iterations'] > 0, counters)
    checks.add('host_route', reference_counters['device_newton_iterations'] == 0, reference_counters)
    for name in ('angles', 'torques'):
        series, target = np.array(getattr(physics.band, name)), np.array(getattr(reference.band, name))
        checks.add_error(name, _scaled_difference(series, target), _RO_TOLERANCE)
    checks.add_error('potential', _scaled_difference(physics.values, reference.values), _RO_TOLERANCE)
    energies = physics.scalars()
    checks.add_error('energy_balance', abs(energies['energy_balance_error'])
                     / max(abs(energies['input_energy']), abs(energies['magnetic_energy'])), _RO_ENERGY_TOLERANCE)
    device = physics._newton_device
    physics._build_linear()
    checks.add('kept_on_rebuild', device is not None and physics._newton_device is device)
    physics._drop_device_newton()
    return checks.result()


# ---- magnetic_transient_device_runs: cpu against gpu ----
_RN_SIZE, _RN_CORE = (40e-3, 40e-3), (17e-3, 23e-3)   # m, window; x range of the saturating core column (full height)
_RN_COILS = {'go': (12e-3, 16e-3), 'ret': (24e-3, 28e-3)}   # m, x ranges (y 16 to 24 mm)
_RN_TURNS, _RN_SOURCE = 10, 60.0               # turns, V: the core passes J_s within the run
_RN_NETLIST = f'V1 in 0 DC {_RN_SOURCE:g}\nR1 in a 0.01\nX1 a b go\nX2 b 0 ret'
_RN_STEP, _RN_DURATION = 1e-5, 2e-4            # s
_RN_NEWTON = 1e-10                             # nonlinear_tolerance of every run
_RN_TOLERANCE = 1e-7   # both backends stop at a Newton change of _RN_NEWTON (the last steps converge superlinearly)


def _circuit_spec():
    """A coil pair around a saturating core column, periodic in y, on a DC source through a resistor."""
    from .periodic import PERIODIC_FEATURE
    geometry = [GeometrySpec(name, 'rectangle', {'x0': x0, 'y0': 16e-3, 'x1': x1, 'y1': 24e-3})
                for name, (x0, x1) in _RN_COILS.items()]
    geometry.append(GeometrySpec('core', 'rectangle', {'x0': _RN_CORE[0], 'y0': 0.0, 'x1': _RN_CORE[1],
                                                       'y1': _RN_SIZE[1]}))
    features = [FeatureSpec('rows', PERIODIC_FEATURE, ['y_hi'], {'source_face': 'y_lo', 'periodicity': 'periodic',
                                                                 'transform': 'translation', 'cells': 1})]
    features += [FeatureSpec(name, 'coil', [name], {'drive': 'circuit', 'turns': _RN_TURNS, 'direction': direction})
                 for name, direction in (('go', '+z'), ('ret', '-z'))]
    features.append(FeatureSpec('circuit', 'external_circuit', [], {'netlist': _RN_NETLIST}))
    materials = [MaterialSpec('copper', properties={'sigma_dc': 5.8e7}, selection=list(_RN_COILS)),
                 MaterialSpec('steel', properties={'mu_dc': 1000.0, 'saturation_polarization': 2.0},
                              selection=['core'])]
    return _spec('Transient magnetics: coil pair on a saturating core, circuit drive, periodic', _RN_SIZE, features,
                 2e-3, materials, geometry, {'time_step': _RN_STEP, 'thickness': 0.1,
                                             'nonlinear_max_iterations': 100}, _RN_DURATION)


def _hysteretic_spec():
    """Half a period of the Jiles-Atherton sample of magnetic_transient_ja_loop."""
    spec = _ja_spec(_JA_HYSTERETIC)
    spec.study.settings['duration'] = 0.5 / _JA_FREQUENCY
    return spec


_RN_SPECS = {'circuit': _circuit_spec, 'bh_curve': lambda: _saturation_spec('bh_curve'),
             'saturation': lambda: _saturation_spec('saturation'), 'hysteretic': _hysteretic_spec}


def _run_specs():
    specs = {}
    for name, build in _RN_SPECS.items():
        for backend in ('cpu', 'gpu'):
            spec = build()
            spec.solver_defaults.backend = backend
            spec.physics[0].settings['nonlinear_tolerance'] = _RN_NEWTON
            specs[f'{name}_{backend}'] = spec
    return specs


def _run_series(name, results) -> np.ndarray:
    if name == 'circuit':
        return np.array([float(value) for value in results.result(_PHYSICS, 'circuit')['current_R1']])
    return np.array([float(value) for value in results.result(_PHYSICS, 'loop')['series']['B_x']])


def _check_runs(results_by_name):
    """Per model the series (circuit current, element B) of the gpu run against the cpu one."""
    checks = SubChecks()
    on_device = skip_without_cudss() is None   # else Automatic is host SuperLU: the host route on both backends
    for name in _RN_SPECS:
        gpu, cpu = results_by_name[f'{name}_gpu'], results_by_name[f'{name}_cpu']
        series, expected = _run_series(name, gpu), _run_series(name, cpu)
        checks.add(f'{name}_steps', series.size == expected.size > 1, series.size)
        if series.size == expected.size:
            checks.add_error(name, _scaled_difference(series, expected), _RN_TOLERANCE)
        counters = gpu.summary()['solvers'][_PHYSICS]['counters']
        device_only = counters['device_newton_iterations'] == counters['newton_iterations']
        checks.add(f'{name}_route', device_only == on_device, counters)
    return checks.result()


TRANSIENT_DEVICE_SELFTEST_CASES = (
    SelfTestCase(
        name='magnetic_transient_device_evaluation',
        label='Magnetic fields transient: element kernels of the device Newton loop vs the host evaluation',
        description=('No run (needs cuDSS): a 12 x 14 mm window of about 1 mm triangles with one strip each of a '
                     'current-driven conductor, a linear anisotropic magnet, a saturation_polarization steel, two '
                     'bh_curves, a Jiles-Atherton steel with a remanence and a nonlinear magnet, planar and '
                     'axisymmetric, at a random nodal A and in a uniform field on a bh_curve node (slope jump): '
                     'force, B, H, element means, energies, tangent entries, residual norm and its floor of '
                     'transient_device against '
                     f'_constitutive / _tangent_matrix / _residual_norm ({_EV_TOLERANCE:g} of the largest entry: the '
                     'same float64 formulas in another order); the real cuDSS factor against the host operator '
                     f'(backward error {_EV_SOLVE_TOLERANCE:g}).'),
        specs=no_runs, check=_check_evaluation, backends=('gpu',)),
    SelfTestCase(
        name='magnetic_transient_device_rotor',
        label='Magnetic fields transient: dynamic rotor on the device Newton loop vs the host evaluation',
        description=(f'No run (needs cuDSS): the magnet rotor, bordered conductor and band of '
                     'magnetic_transient_condensed_band with a saturating stator ring '
                     f'(J_s {_RO_POLARIZATION:g} T), {_RO_STEPS} backward-Euler steps on the gpu backend: angles, '
                     f'torques and nodal A of the two routes within {_RO_TOLERANCE:g} (Newton tolerance '
                     f'{_RO_NEWTON:g} inside the secant loop of the angle), energy_balance_error relative '
                     f'{_RO_ENERGY_TOLERANCE:g}, the device data kept by a rebuild of the same structure.'),
        specs=no_runs, check=_check_rotor_routes, backends=('gpu',)),
    SelfTestCase(
        name='magnetic_transient_device_cpu_gpu',
        label='Magnetic fields transient: nonlinear runs, gpu against cpu backend',
        description=('Runs on both backends (gpu with cuDSS: the device Newton loop, a real factor; cpu: the host '
                     'evaluation, a complex factor): a coil pair on a saturating core driven by an external circuit '
                     'beside a periodic condition (circuit current), the bh_curve and saturation_polarization ramps of '
                     'magnetic_transient_saturation_ramp and half a period of the hysteretic loop of '
                     f'magnetic_transient_ja_loop (element B): every step within {_RN_TOLERANCE:g} of the largest '
                     f'value (Newton tolerance {_RN_NEWTON:g}).'),
        specs=_run_specs, check=_check_runs, backends=('cpu', 'gpu')),
)
