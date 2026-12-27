"""Self-tests of the device steps of the dynamic FEM solids (structural_dynamics_device.py) against the host steps of
the same solid on the same cuDSS 'linear' solver (_device_dynamics False): definition / definition3d register them."""
import math

import numpy as np

from ...model.schema import SelfTestCase
from ...model.selftest_helpers import scaled_worst_result, skip_without_cudss

# A 1 mm two-material solid from an initial velocity under a traction and a held displacement of time t, a temperature
# injected during the run (the loads assembled again, the buffered probe rows evaluated first) and a density change (new
# matrices and factor). Same formulas, factor and solve: the two states differ by rounding, amplified by the condition
# number of J (~1e4 at this step) and in a by the differences of u over c0 dt^2: 1e-7 of each quantity's maximum. The
# probe records are float32 averages: 2e-6 of the largest sample. A wrong weight, a stale load, a lost or shifted row
# or a wrong temperature gives > 1e-3.
_STATE_TOLERANCE, _PROBE_TOLERANCE = 1e-7, 2e-6
_YOUNGS, _POISSON, _DENSITY, _ALPHA = 70e9, 0.25, 2700.0, 2e-5
_SIZE = 1e-3
_DT = 2e-8                  # s: a P wave crosses ~0.12 mm per step
_VISCOSITY = 30.0           # Pa s: beta_K ~ 1e-9 s of the shear part
_AMPLITUDE = 2e7            # Pa of the traction, constant part of the other component a quarter
_HELD_AMPLITUDE = 2e-7      # m
_ANGULAR = 2.0 * math.pi / (25.0 * _DT)
_INJECT_STEPS, _DENSITY_STEP = (11, 12), 23


def _set_materials(domain, second, viscous):
    values = {'youngs_modulus': _YOUNGS, 'poisson_ratio': _POISSON, 'rho': _DENSITY, 'alpha_xx': _ALPHA,
              'alpha_yy': _ALPHA, 'alpha_zz': _ALPHA, **({'viscosity': _VISCOSITY} if viscous else {})}
    materials = domain.materials
    materials.add_properties({name: 0.0 for name in values if name not in materials.property_names()})
    for name, value in values.items():
        materials.assign(name, None, value)
    materials.assign('youngs_modulus', second, 3.0 * _YOUNGS)


def _drive(physics, held_mask, axes):
    """A traction whose first component follows t on x_hi and a held displacement of t on held_mask."""
    from .definition_dynamics import follow_time_held, follow_time_loads
    constant = (0.25 * _AMPLITUDE,) * (len(axes) - 1)

    def add_traction(*values):
        physics.add_face_traction('x_hi', *values)
    add_traction(0.0, *constant)
    names = tuple(f't_{axis}' for axis in axes)
    follow_time_loads(physics, {names[0]: lambda t: _AMPLITUDE * math.sin(_ANGULAR * t)}, names, {names[0]: 0.0},
                      add_traction, 'self-test traction')
    held = tuple(f'u_{axis}' for axis in 'xyz')
    follow_time_held(physics, {'u_y': lambda t: _HELD_AMPLITUDE * (1.0 - math.cos(0.5 * _ANGULAR * t))}, held,
                     held_mask, 'self-test displacement')


def _run(physics, probes, reaction_mask, steps) -> dict:
    """{quantity: host array} of a run of `steps` steps: the probe series, the end state, reactions half way and at the
    end, energies; with the counters."""
    n_elements = physics.domain.n_elements
    found = {}
    for step in range(steps):
        if step in _INJECT_STEPS:
            physics.inject_source('temperature_rise', np.linspace(0.0, 20.0 + step, n_elements))
        if step == _DENSITY_STEP:
            physics.domain.materials.assign('rho', None, 1.3 * _DENSITY)
            physics.materials_changed({'rho'})
        physics.step(step * _DT, _DT)
        if step == steps // 2:
            found['reaction half way'] = np.array(physics.system.reaction(reaction_mask))
            found['displacement half way'] = np.array(physics.system.unknown)
    physics.step(steps * _DT, math.inf)
    integrator = physics._integrator
    found.update({'displacement': np.array(physics.system.unknown), 'velocity': np.array(integrator.v),
                  'acceleration': np.array(integrator.a), 'load': np.array(physics.system.load),
                  'reaction': np.array(physics.system.reaction(reaction_mask)),
                  'energies': np.array([physics.scalars()[name] for name in ('kinetic_energy', 'strain_energy',
                                                                             'dissipated_energy')])})
    series = {name: probe.get_data() for name, probe in probes.items()}
    return {'state': found, 'series': series, 'counters': physics.work_counters()}


def _compare(build, steps) -> tuple:
    """(errors, tolerances, details) of build(device) -> (physics, probes, reaction mask) stepped on both routes."""
    host, device = (_run(*build(on_device), steps) for on_device in (False, True))
    errors, tolerances = {}, {}
    for name, expected in host['state'].items():
        scale = float(np.max(np.abs(expected)))
        errors[name] = float(np.max(np.abs(device['state'][name] - expected))) / (scale if scale > 0.0 else 1.0)
        tolerances[name] = _STATE_TOLERANCE
    for name, (times, values) in host['series'].items():
        device_times, device_values = device['series'][name]
        if not np.array_equal(times, device_times) or len(times) != steps + 1:
            errors[f'probe {name}'] = math.inf
        else:
            scale = float(np.max(np.abs(values)))
            errors[f'probe {name}'] = float(np.max(np.abs(device_values - values))) / (scale if scale > 0.0 else 1.0)
        tolerances[f'probe {name}'] = _PROBE_TOLERANCE
    counters = device['counters']
    # the start load, the traction column and one assembly per injection step and per density change (whose
    # materials_changed also makes the one whole-mesh output pass of both routes)
    uploads = 2 + len(_INJECT_STEPS) + 1
    routes = {'the device route ran': counters.get('dynamic_device_steps') == steps,
              'the host route ran': 'dynamic_device_steps' not in host['counters'],
              'loads uploaded only when changed': counters.get('dynamic_load_uploads') == uploads,
              'whole-mesh output passes as on the host': (counters.get('output_evaluations', 0)
                                                           == host['counters'].get('output_evaluations', 0))}
    for name, holds in routes.items():
        errors[name], tolerances[name] = 0.0 if holds else math.inf, 1.0
    return errors, tolerances, {'device_counters': counters, 'host_counters': host['counters']}


def _solver():
    from ...solvers.sparse_direct import SparseDirectSolver
    return SparseDirectSolver('cudss', backend='gpu')


def _merge(cases) -> dict:
    """Case record of {variant: (errors, tolerances, details)}."""
    errors, tolerances = ({f'{variant}: {name}': value for variant, parts in cases.items()
                           for name, value in parts[index].items()} for index in (0, 1))
    return scaled_worst_result(errors, tolerances, **{variant: parts[2] for variant, parts in cases.items()})


# ---- triangles: P2, 300 steps (more than one probe table and several finite checks) ----
def _triangles(on_device, discretization, viscous, scheme, **settings):
    from ...fem.domain import TriangleDomain
    from ...fem.selftests_harmonic import _rectangle_mesh
    from .solver_fem import SolidMechanicsFEMPhysics
    from .structural_dynamics import DynamicsSettings
    mesh = _rectangle_mesh(np.linspace(0.0, _SIZE, 9), np.linspace(0.0, 0.6 * _SIZE, 5))
    domain = TriangleDomain(mesh, backend='gpu')
    physics = SolidMechanicsFEMPhysics(domain, linear_solver=_solver(), discretization=discretization,
                                       dynamics=DynamicsSettings(scheme, _DT, **settings))
    physics._device_dynamics = on_device
    _set_materials(domain, mesh.centroids()[:, 0] > 0.5 * _SIZE, viscous)
    support = physics.hold_face('x_lo', 0.0, None)
    moved = physics.hold_face('y_lo', None, 0.0)
    _drive(physics, moved, 'xy')
    physics.add_initial_values(np.ones(mesh.n_elements, dtype=bool), (None, None), (lambda points: 1e3 * points[:, 0],
                                                                                     None))
    node = int(np.argmin(np.sum((mesh.points - np.array([0.5, 0.3]) * _SIZE) ** 2, axis=1)))
    probes = {name: physics.add_node_probe(node, name) for name in ('u_x', 'u_abs', 'v_y', 'a_abs', 'stress_xx',
                                                                    'von_mises', 'strain_energy_density')}
    return physics, probes, support


def _non_finite_error() -> float:
    """0 when a device run with a NaN load raises at the next host read, naming the step; else inf."""
    physics, _, _ = _triangles(True, 'linear', False, 'newmark')
    for step in range(3):
        if step == 1:
            physics.inject_source('body_force_y', np.full(physics.domain.n_elements, math.nan))
        physics.step(step * _DT, _DT)
    try:
        physics.step(3 * _DT, math.inf)
    except ValueError as error:
        return 0.0 if 'not finite' in str(error) and f'{2 * _DT:.6g} s' in str(error) else math.inf
    return math.inf


def _check_triangles(_):
    skipped = skip_without_cudss()
    if skipped:
        return skipped
    cases = {
        'newmark P2': _compare(lambda device: _triangles(device, 'quadratic', False, 'newmark'), 300),
        'generalized_alpha P1 Rayleigh': _compare(lambda device: _triangles(
            device, 'linear', False, 'generalized_alpha', rho_infinity=0.7, rayleigh_alpha=2e4, rayleigh_beta=2e-9),
                                                  60)}
    cases['non-finite load'] = ({'raised': _non_finite_error()}, {'raised': 1.0}, {})
    return _merge(cases)


# ---- tetrahedra: P2, 70 steps ----
def _tetrahedra(on_device, viscous, scheme, **settings):
    from ...fem.domain3d import TetrahedronDomain
    from ...fem.mesh3d import structured_box_mesh
    from .solver_fem3d import SolidMechanicsFEMPhysics3D
    from .structural_dynamics import DynamicsSettings
    mesh = structured_box_mesh(*(np.linspace(0.0, size * _SIZE, count) for size, count in ((1.0, 6), (0.6, 4),
                                                                                          (0.4, 3))))
    domain = TetrahedronDomain(mesh, backend='gpu')
    physics = SolidMechanicsFEMPhysics3D(domain, order=2, linear_solver=_solver(),
                                         dynamics=DynamicsSettings(scheme, _DT, **settings))
    physics._device_dynamics = on_device
    _set_materials(domain, mesh.centroids()[:, 0] > 0.5 * _SIZE, viscous)
    support = physics.hold_face('x_lo', 0.0, None, 0.0)
    moved = physics.hold_face('y_lo', None, 0.0, None)
    _drive(physics, moved, 'xyz')
    physics.add_initial_values(np.ones(mesh.n_elements, dtype=bool), (None,) * 3,
                               (None, None, lambda points: 1e3 * points[:, 0]))
    point = np.array([0.52, 0.31, 0.22]) * _SIZE
    probes = {name: physics.add_probe_at(point, name) for name in ('u_z', 'u_abs', 'v_abs', 'a_x', 'stress_xx',
                                                                   'von_mises', 'strain_energy_density')}
    return physics, probes, support


def _check_tetrahedra(_):
    skipped = skip_without_cudss()
    if skipped:
        return skipped
    return _merge({
        'newmark viscous': _compare(lambda device: _tetrahedra(device, True, 'newmark'), 70),
        'generalized_alpha Rayleigh viscous': _compare(lambda device: _tetrahedra(
            device, True, 'generalized_alpha', rho_infinity=0.5, rayleigh_alpha=2e4, rayleigh_beta=2e-9), 40)})


_COMPARED = ('an initial velocity, a traction and a held displacement of t, a temperature injected at two steps and a '
             'density change during the run; displacement, velocity, acceleration, load, reactions and energies within '
             '1e-7 of their largest value (rounding through one factor), the displacement, rate, stress and energy '
             'probes of every step within 2e-6 (float32 records), and by the counters that the device route ran and '
             'uploaded the loads only when they changed. measured = error in tolerance units, tolerance 1.')

DYNAMICS_DEVICE_CASES_2D = (
    SelfTestCase(
        name='solid_fem_dynamics_device',
        label='Device steps of the dynamic solid = its host steps (triangles)',
        description=('Newmark (P2, 300 steps) and damped generalised-alpha (P1) on the GPU with cuDSS, in device '
                     'memory and on the host: ' + _COMPARED + ' A NaN load must raise at the next host read, naming '
                     'the step.'),
        specs=lambda: {}, check=_check_triangles, max_wall_time=120.0, backends=('gpu',)),
)

DYNAMICS_DEVICE_CASES_3D = (
    SelfTestCase(
        name='solid_fem3d_dynamics_device',
        label='Device steps of the dynamic solid = its host steps (tetrahedra)',
        description=('Newmark and Rayleigh-damped generalised-alpha with a viscous material (P2), GPU with cuDSS, '
                     'stepped in device memory and on the host: ' + _COMPARED),
        specs=lambda: {}, check=_check_tetrahedra, max_wall_time=120.0, backends=('gpu',)),
)
