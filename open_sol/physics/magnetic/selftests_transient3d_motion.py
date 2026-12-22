"""Self-test of the moving conductors of magnetic_fields_transient_3d (motion3d, Eulerian): a conducting square bar
along z (ends on the insulation faces z_lo / z_hi, the electrodes joined at infinity) spinning about its own axis in a
uniform transverse field B0 x (H_x applied on y_lo / y_hi, perfect magnetic conductor on x_lo / x_hi). At low magnetic
Reynolds number v x B = -omega B0 (x - x_c) z drives J_z = -sigma omega B0 (x - x_c) (no net current, divergence-free,
the first-order reaction field adds no torque by the bar's x / y symmetry; the square bar is not invariant under
the rotation, so this is the drawn instant's answer: check_invariance off), so the drag torque about the axis is T =
-sigma omega B0^2 L w_y w_x^3 / 12, the mechanical power int v . (J x B) dV = omega T and the ohmic loss -omega T once
the field step has diffused in. Linear elements with backward Euler and quadratic with BDF2; the energy bookkeeping
(with the mechanical term) closes. The streamline stabilisation (invisible at the bar's Pe) is checked at the function
level at Pe 2-5 (_check_streamline: no run), and so is the invariance refusal that the bar case switches off
(_check_invariance: refuse_variant_region on a small Kuhn box mesh, no run). A bar braked by a coil, its speed from its
equation of motion beside an external circuit (_check_spin_circuit, scripted): against the coil's own voltage drive, and
by the identities of every accepted sub-step over a switching event. The same bar driven by external fields alone
(_check_spin_field, scripted): braked by a static field against its closed form, spun up by a rotating one with the
field held on the faces, beside infinite elements and a BEM exterior. A slab translating by its equation of motion
through a static field held on the faces (_check_slide_field, scripted), against its closed form, in full and as half a
model on a mirror plane. A plate sliding past a row of magnets and the poles of a disc turning below them, by their
equations of motion beside periodic / sector conditions (_check_spin_periodic, scripted): cell against cells, and the
whole-machine identities. Registered by definition_transient3d."""
import math

import numpy as np

from ...core.constants import MU0
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import FeatureSpec, MaterialSpec
from .selftests_3d import _box
from .selftests_transient3d import _QUIET_GAUGE, _derived, _scalar_value, _spec

_SPIN_SIZE = (6e-3, 6e-3, 1.5e-3)      # m window: 8 x 8 x 2 cubes, 4 x 4 across the bar (no variation along z)
_SPIN_CELL = 7.5e-4                     # m
_SPIN_BAR = ((1.5e-3, 1.5e-3), (4.5e-3, 4.5e-3))   # m: the bar's (x, y) corners, w_x = w_y = 3 mm, full height
_SPIN_SIGMA = 1e6                       # S/m
_SPIN_FIELD = 1e5                       # A/m applied H_x (B0 = 0.126 T), stepped on at t = 0+
_SPIN_RPM = 500.0                       # omega = 52.4 rad/s: Rm = mu0 sigma omega w^2 = 6e-4, Pe = 6e-5
_SPIN_STEP, _SPIN_STEPS = 5e-6, 20      # s (the bar's diffusion time mu0 sigma w^2 / pi^2 ~ 1.1 us)
_SPIN_RUNS = {'linear': 'backward_euler', 'quadratic': 'bdf2'}
_SPIN_TORQUE_TOLERANCE = 1e-4           # O(Rm^2) and the Kuhn mesh's asymmetry x Rm
_SPIN_IDENTITY_TOLERANCE = 1e-9         # power = omega T (the same rule-point sums)
_SPIN_LOSS_TOLERANCE = 1e-6             # ohmic loss = -power once dA/dt has decayed
_SPIN_BALANCE_TOLERANCE = 1e-8          # |energy_balance_error| / eddy_energy (a linear model: solve rounding)
_SPIN_VALUES = {'torque': 'rotor_axis_torque', 'power': 'rotor_power', 'loss': 'eddy_loss',
                'mechanical': 'mechanical_power', 'balance': 'energy_balance_error', 'eddy_energy': 'eddy_energy'}


def _spin_centre():
    (x0, y0), (x1, y1) = _SPIN_BAR
    return 0.5 * (x0 + x1), 0.5 * (y0 + y1)


def _spin_spec(order):
    centre_x, centre_y = _spin_centre()
    (x0, y0), (x1, y1) = _SPIN_BAR
    features = [FeatureSpec('sides', 'perfect_magnetic_conductor', ['x_lo', 'x_hi']),
                FeatureSpec('ends', 'magnetic_insulation', ['z_lo', 'z_hi']),
                FeatureSpec('applied', 'magnetic_field', ['y_lo', 'y_hi'],
                            {'H_x': _SPIN_FIELD, 'H_y': 0.0, 'H_z': 0.0, 'waveform': 'constant', 'frequency': 0.0,
                             'phase': 0.0}),
                FeatureSpec('rotor', 'moving_conductor', ['bar'],
                            {'motion': 'rotation', 'axis_x': 0.0, 'axis_y': 0.0, 'axis_z': 1.0, 'centre_x': centre_x,
                             'centre_y': centre_y, 'centre_z': 0.0, 'speed': _SPIN_RPM, 'max_peclet': 1.0,
                             'check_invariance': False})]
    return _spec(f'3D transient motion: square bar spinning in a transverse field ({order})', _SPIN_SIZE, features,
                 _SPIN_CELL, [MaterialSpec('aluminium', properties={'sigma_dc': _SPIN_SIGMA}, selection=['bar'])],
                 [_box('bar', (x0, y0, 0.0), (x1, y1, _SPIN_SIZE[2]))],
                 {'time_step': _SPIN_STEP, 'time_scheme': _SPIN_RUNS[order], 'discretization': order,
                  'gauge_regularization': _QUIET_GAUGE},
                 _SPIN_STEP * _SPIN_STEPS,
                 derived_values=[_scalar_value(name, scalar) for name, scalar in _SPIN_VALUES.items()])


def _spin_runs():
    return {order: _spin_spec(order) for order in _SPIN_RUNS}


def _spin_torque():
    """-sigma omega B0^2 L w_y w_x^3 / 12 [N m] about +z."""
    (x0, y0), (x1, y1) = _SPIN_BAR
    omega = _SPIN_RPM * 2.0 * math.pi / 60.0
    return -_SPIN_SIGMA * omega * (MU0 * _SPIN_FIELD) ** 2 * _SPIN_SIZE[2] * (y1 - y0) * (x1 - x0) ** 3 / 12.0


def _check_spin(results_by_name):
    """Per order: the axis torque against _spin_torque; the region power against omega x torque and against the window
    mechanical_power; eddy_loss against -power; |energy_balance_error| / eddy_energy."""
    omega = _SPIN_RPM * 2.0 * math.pi / 60.0
    expected = _spin_torque()
    checks = SubChecks()
    for order, results in results_by_name.items():
        values = {name: _derived(results, name) for name in _SPIN_VALUES}
        checks.add_relative(f'{order}_torque', values['torque'], expected, _SPIN_TORQUE_TOLERANCE)
        checks.add_relative(f'{order}_power', values['power'], omega * values['torque'], _SPIN_IDENTITY_TOLERANCE)
        checks.add_relative(f'{order}_mechanical_power', values['mechanical'], values['power'],
                            _SPIN_IDENTITY_TOLERANCE)
        checks.add_relative(f'{order}_loss', values['loss'], -values['power'], _SPIN_LOSS_TOLERANCE)
        checks.add_error(f'{order}_balance', abs(values['balance']) / abs(values['eddy_energy']),
                         _SPIN_BALANCE_TOLERANCE)
    return checks.result(expected_torque=expected)


# streamline stabilisation (function level, no run): one skewed tetrahedron
_STREAM_POINTS = ((0.0, 0.0, 0.0), (1.1e-3, 0.1e-3, 0.2e-3), (0.2e-3, 0.9e-3, 0.1e-3), (0.3e-3, 0.2e-3, 1.2e-3))  # m
_STREAM_MU_R = 2.0                      # initial relative permeability (Pe scales with it)
_STREAM_SIGMA_SHAPE = (1.0, 0.6, 0.8)   # per-axis sigma / sigma_max (Pe takes the largest)
_STREAM_FIELD = (0.3, -0.5, 0.7)        # T: the uniform B of the test potential A = B x r / 2
_STREAM_VELOCITY = (2.0, -1.0, 2.0)     # m/s translation (oblique: every N component is used)
_STREAM_AXIS, _STREAM_CENTRE, _STREAM_RPM = (1.0, 2.0, 2.0), (-1e-3, 2e-3, 0.5e-3), 3000.0   # rotation, axis / 3
_STREAM_PECLET = {'translation': 5.0, 'rotation': 2.0}   # element Peclet numbers the sigma is chosen for
_STREAM_UPWIND_PECLET = (1e-6, 5e-4, 2e-3, 0.05, 0.7, 2.0, 5.0, 10.0, 40.0)   # both sides of UPWIND_SERIES
_STREAM_UPWIND_TOLERANCE = 1e-8         # coth Pe - 1 / Pe loses ~1 / Pe^2 x eps just above UPWIND_SERIES
_STREAM_BLOCK_TOLERANCE = 1e-10         # exact rules on an affine element: rounding


def _upwind_reference(peclet):
    """coth Pe - 1 / Pe in closed form, its series Pe / 3 - Pe^3 / 45 + 2 Pe^5 / 945 below 0.05."""
    if peclet < 0.05:
        return peclet / 3.0 - peclet ** 3 / 45.0 + 2.0 * peclet ** 5 / 945.0
    return math.cosh(peclet) / math.sinh(peclet) - 1.0 / peclet


def _skew(vector):
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def _streamline_expected(motion, corners, field):
    """(int B . N B dV of the uniform field B over the tetrahedron, the region, sigma_max) by hand: N = nu_a (|v|^2 I -
    v v^T) / |v|_max^2, nu_a = xi(Pe) sigma_max |v|_max h / 2, Pe = mu0 mu_r sigma_max |v|_max h / 2 (h the longest
    edge, |v|_max the largest corner speed), sigma_max chosen for _STREAM_PECLET[motion]. The integrand |v x B|^2 is
    constant (translation) or the quadratic d^T W^T (|B|^2 I - B B^T) W d of d = r - c, v = W d (rotation), integrated
    exactly with int d d^T dV = V / 20 (sum d_a d_a^T + (sum d_a)(sum d_a)^T) over the corners."""
    from .motion3d import moving_conductor
    spans = corners[1:] - corners[0]
    volume = abs(float(np.linalg.det(spans))) / 6.0
    longest = max(float(np.linalg.norm(corners[a] - corners[b])) for a in range(4) for b in range(a + 1, 4))
    across = float(field @ field) * np.eye(3) - np.outer(field, field)
    if motion == 'translation':
        velocity = np.asarray(_STREAM_VELOCITY)
        region = moving_conductor('slab', np.ones(1, dtype=bool), 'translation', velocity, (0.0, 0.0, 1.0),
                                  (0.0, 0.0, 0.0), 0.0, 1.0, 'streamline self-test', stabilization='streamline')
        fastest = float(np.linalg.norm(velocity))
        integral = volume * float(velocity @ across @ velocity)
    else:
        axis = np.asarray(_STREAM_AXIS) / 3.0
        centre = np.asarray(_STREAM_CENTRE)
        region = moving_conductor('rotor', np.ones(1, dtype=bool), 'rotation', (0.0, 0.0, 0.0), axis, centre,
                                  _STREAM_RPM, 1.0, 'streamline self-test', stabilization='streamline')
        spin = _skew(_STREAM_RPM * 2.0 * math.pi / 60.0 * axis)   # v = spin @ (r - c)
        arms = corners - centre
        fastest = float(np.linalg.norm(arms @ spin.T, axis=1).max())
        moments = volume / 20.0 * (arms.T @ arms + np.outer(arms.sum(axis=0), arms.sum(axis=0)))
        integral = float(np.trace(spin.T @ across @ spin @ moments))
    peclet = _STREAM_PECLET[motion]
    sigma_max = 2.0 * peclet / (MU0 * _STREAM_MU_R * fastest * longest)
    reluctivity = _upwind_reference(peclet) * sigma_max * fastest * longest / 2.0
    return reluctivity / fastest ** 2 * integral, region, sigma_max


def _check_streamline(_results):
    """upwind_weight against coth Pe - 1 / Pe; streamline_blocks on one skewed tetrahedron (Nedelec degree 1 and 2,
    translation at Pe 5 and rotation at Pe 2, mu_r 2, anisotropic sigma): the quadratic form a^T K a of the exact
    interpolant a of A = B x r / 2 (edge line integrals, prolongated for degree 2) against _streamline_expected, the
    same for B along v (translation: 0), and the block's symmetry."""
    from ...fem.dofs3d import nedelec_degree_prolongation, nedelec_dofs_3d
    from ...fem.mesh3d import build_tetrahedron_mesh
    from .motion3d import streamline_blocks, upwind_weight
    checks = SubChecks()
    for peclet in _STREAM_UPWIND_PECLET:
        checks.add_relative(f'upwind_weight_{peclet:g}', float(upwind_weight(peclet)), _upwind_reference(peclet),
                            _STREAM_UPWIND_TOLERANCE)
    corners = np.asarray(_STREAM_POINTS)
    mesh = build_tetrahedron_mesh(corners, [[0, 1, 2, 3]])
    corners = mesh.points[mesh.tets[0]]
    start, end = mesh.points[mesh.edges[:, 0]], mesh.points[mesh.edges[:, 1]]
    elements = np.zeros(1, dtype=np.int64)
    permeability = np.full(1, _STREAM_MU_R)
    along = np.asarray(_STREAM_VELOCITY) / float(np.linalg.norm(_STREAM_VELOCITY))
    for degree in (1, 2):
        dofs = nedelec_dofs_3d(mesh, degree)
        embed = None if degree == 1 else nedelec_degree_prolongation(dofs)
        for motion in ('translation', 'rotation'):
            for label, field in (('field', np.asarray(_STREAM_FIELD)), ('along_v', 0.6 * along)):
                if label == 'along_v' and motion == 'rotation':
                    continue
                expected, region, sigma_max = _streamline_expected(motion, corners, field)
                sigma = sigma_max * np.asarray([_STREAM_SIGMA_SHAPE])
                block = streamline_blocks(dofs, sigma, permeability, elements, region, 2 * degree)[0]
                edges = np.einsum('ec,ec->e', 0.5 * np.cross(field, 0.5 * (start + end)), end - start)
                values = (edges if embed is None else embed @ edges)[dofs.element_dofs[0]]
                energy = float(values @ block @ values)
                name = f'degree{degree}_{motion}_{label}'
                if label == 'along_v':   # no reluctivity along v: zero against a field across v (along x z)
                    scale, _, _ = _streamline_expected(motion, corners, np.cross(field, (0.0, 0.0, 1.0)))
                    checks.add_error(name, abs(energy) / scale, _STREAM_BLOCK_TOLERANCE, value=energy)
                else:
                    checks.add_relative(name, energy, expected, _STREAM_BLOCK_TOLERANCE)
                    checks.add_error(f'{name}_symmetry', float(np.abs(block - block.T).max() / np.abs(block).max()),
                                     _STREAM_BLOCK_TOLERANCE)
    return checks.result(peclet=_STREAM_PECLET)


# ---- magnetic_transient_3d_invariance_refusal (function level, no run) ----
# 16 x 16 x 4 Kuhn cubes of 0.5 mm; the bar spans 10 x 10 of them across (x, y in 1.5 - 6.5 mm) and the full height,
# so rotating it by the 0.7 rad test angle moves its corner faces ~0.9 mm (~2 cells, beyond the one-layer tolerance)
# off its sides, while the images stay inside the window
_INV_EDGES = (np.linspace(0.0, 8e-3, 17), np.linspace(0.0, 8e-3, 17), np.linspace(0.0, 2e-3, 5))   # m
_INV_BAR = (1.5e-3, 6.5e-3)             # m: the bar's x and y range (cell edges)
_INV_CENTRE = (4e-3, 4e-3, 0.0)         # m: its axis, along z
_INV_SIGMA = 1e6                        # S/m


def _check_invariance(_results):
    """refuse_variant_region on a square bar along z through the window (touching z_lo / z_hi): rotating about its
    own axis is refused (geometry: its corners sweep out of it), and so is anisotropic sigma across the axis (the
    tensor rule); translating along its axis passes (an infinite slab direction), translating across it is refused
    (it would leave through x_hi, which it does not reach)."""
    from types import SimpleNamespace
    from ...core.constants import FACES_3D
    from ...fem.mesh3d import structured_box_mesh, window_faces
    from ...fem.sampling3d import PointLocator3D
    from .motion3d import moving_conductor, refuse_variant_region
    mesh = structured_box_mesh(*_INV_EDGES)
    domain = SimpleNamespace(mesh=mesh, locate=PointLocator3D(mesh).locate)   # the two members the check reads
    centroids = mesh.centroids()
    low, high = _INV_BAR
    mask = ((centroids[:, :2] > low) & (centroids[:, :2] < high)).all(axis=1)
    elements = np.flatnonzero(mask)
    side_faces = np.unique(np.concatenate([window_faces(mesh, face) for face in FACES_3D]))
    touched = {'z_lo', 'z_hi'}
    isotropic = np.full((elements.size, 3), _INV_SIGMA)
    permeability = np.ones((elements.size, 3))
    label = 'invariance self-test'

    def region(motion, velocity=(0.0, 0.0, 0.0)):
        return moving_conductor('bar', mask, motion, velocity, (0.0, 0.0, 1.0), _INV_CENTRE, 100.0, 1.0, label)

    def refusal(motion, velocity=(0.0, 0.0, 0.0), sigma=isotropic):
        try:
            refuse_variant_region(domain, region(motion, velocity), elements, side_faces, touched, sigma,
                                  permeability, label)
        except ValueError as exc:
            return str(exc)
        return None

    checks = SubChecks()
    message = refusal('rotation')
    checks.add('rotating_square_bar_refused', message is not None and 'not invariant under its rotation' in message,
               message)
    anisotropic = isotropic * np.array([1.0, 2.0, 1.0])
    message = refusal('rotation', sigma=anisotropic)
    checks.add('rotating_anisotropic_sigma_refused', message is not None and 'per-axis sigma_dc' in message, message)
    message = refusal('translation', (0.0, 0.0, 1.0))
    checks.add('translation_along_bar_passes', message is None, message)
    message = refusal('translation', (1.0, 0.0, 0.0))
    checks.add('translation_across_bar_refused',
               message is not None and 'not invariant under its translation' in message, message)
    return checks.result(elements=int(elements.size), mesh_elements=int(mesh.n_elements))


# ---- magnetic_transient_3d_spin_circuit (scripted) ----
# 8 x 8 x 6 Kuhn cubes of 1 mm, insulation on every face: a square winding around z (one cell thick, two high) and in
# its hole a copper bar along x (4 x 2 x 2 cells) spinning about its own axis at Rm = mu0 sigma omega w^2 ~ 1, so the
# coil's impedance moves with the speed; the inertia (far below the bar's own) lets the drag change it within a step
_BRAKE_CELL, _BRAKE_CELLS = 1e-3, (8, 8, 6)                  # m
_BRAKE_BAR = ((2, 3, 2), (6, 5, 4))                          # cells: its corners
_BRAKE_OUTER, _BRAKE_HOLE, _BRAKE_HEIGHT = (1, 7), (2, 6), (2, 4)   # cells: the winding in x and y, its hole, in z
_BRAKE_TURNS, _BRAKE_SIGMA = 100, 5.8e7                      # -, S/m (bar and, with fill 1, winding)
_BRAKE_VOLTAGE, _BRAKE_FREQUENCY, _BRAKE_PHASE = 60.0, 2e3, 30.0   # V, Hz, deg
_BRAKE_STEP = 2e-5                                           # s: 14.4 deg of the source, ~ the coil's L / R
_BRAKE_RPM, _BRAKE_INERTIA = 30000.0, 1e-12                  # rpm at t = 0, kg m^2
_BRAKE_DAMPING, _BRAKE_LOAD = 1e-9, 1e-6                     # N m s, N m
_BRAKE_STEPS, _BRAKE_SWITCH_STEPS = 3, 5
_BRAKE_SWITCHING = 2.4                                       # steps: the source voltage crosses the switch threshold
_BRAKE_SAME = 1e-6                      # one linear system closed twice; the speeds within angle_tolerance / dt, 2e-9
_BRAKE_BALANCE = 1e-7                   # |energy_balance_error| / input energy: solve rounding
_BRAKE_SLOWED = 0.97                    # the brake works: speed after _BRAKE_STEPS below this share of the initial one


class _MotionRecorder:
    """Rows (time, dt, omega, torque about the axis) of the accepted (sub-)steps (solver.step_recorders)."""

    def __init__(self):
        self.rows = []

    def record(self, solver):
        mechanics = solver.moving[0].mechanics
        self.rows.append((solver.time, solver._dt_previous, mechanics.omega, solver.scalars()['bar_axis_torque']))

    def clear(self):
        self.rows.clear()


def _conducting_domain(mesh, sigma):
    """CPU domain of the mesh with sigma [S/m] (n_elements,) and mu_r 1."""
    from ...fem.domain3d import TetrahedronDomain
    domain = TetrahedronDomain(mesh, backend='cpu')
    properties = {f'sigma_dc_{axis}': sigma.astype(np.float32) for axis in ('xx', 'yy', 'zz')}
    properties.update({f'mu_dc_{axis}': np.ones(mesh.n_elements, dtype=np.float32) for axis in ('xx', 'yy', 'zz')})
    domain.materials.add_properties(dict.fromkeys(properties, 0.0))
    for name, values in properties.items():
        domain.materials.assign(name, None, values)
    return domain


def _brake_physics(drive, sigma_winding=_BRAKE_SIGMA, devices=''):
    """The bar and the coil on the sine voltage, its own ('voltage') or a netlist's source at node a ('circuit': devices
    = the netlist between a and the coil at node b), unfinalised, linear elements, backward Euler."""
    from ...core.circuit import FieldCircuit
    from ...fem.mesh3d import structured_box_mesh
    from .solver_transient_fem3d import MagneticTransientFEMPhysics3D
    mesh = structured_box_mesh(*(np.arange(count + 1) * _BRAKE_CELL for count in _BRAKE_CELLS))
    cells = np.floor(mesh.centroids() / _BRAKE_CELL).astype(int)
    bar = ((cells >= _BRAKE_BAR[0]) & (cells < _BRAKE_BAR[1])).all(axis=1)
    plane, height = cells[:, :2], cells[:, 2]
    winding = (((plane >= _BRAKE_OUTER[0]) & (plane < _BRAKE_OUTER[1])).all(axis=1)
               & ~((plane >= _BRAKE_HOLE[0]) & (plane < _BRAKE_HOLE[1])).all(axis=1)
               & (height >= _BRAKE_HEIGHT[0]) & (height < _BRAKE_HEIGHT[1]))
    domain = _conducting_domain(mesh, np.where(bar, _BRAKE_SIGMA, np.where(winding, sigma_winding, 0.0)))
    physics = MagneticTransientFEMPhysics3D(domain, _BRAKE_STEP, discretization='linear',
                                            time_scheme='backward_euler')
    physics.add_coil('coil', winding, 'z', _BRAKE_TURNS, _BRAKE_VOLTAGE, 'sine', _BRAKE_FREQUENCY, _BRAKE_PHASE,
                     drive=drive)
    centre = [0.5 * (low + high) * _BRAKE_CELL for low, high in zip(*_BRAKE_BAR)]
    physics.add_moving_conductor('bar', bar, 'rotation', axis=(1.0, 0.0, 0.0), centre=centre, speed=_BRAKE_RPM,
                                 check_invariance=False, dynamics='dynamic', inertia=_BRAKE_INERTIA,
                                 damping=_BRAKE_DAMPING, load=lambda time, omega, theta: _BRAKE_LOAD)
    if drive == 'circuit':
        physics.circuit = FieldCircuit(f'V1 a 0 SIN(0 {_BRAKE_VOLTAGE:g} {_BRAKE_FREQUENCY:g} 0 0 {_BRAKE_PHASE:g})\n'
                                       f'{devices}\nX1 b 0 coil', 'spin self-test')
    physics.step_recorders.append(_MotionRecorder())
    physics.finalize()
    return physics


def _brake_run(physics, start, stop):
    """[(coil current, axis torque, speed, angle)] after each of the steps start .. stop - 1."""
    rows = []
    for index in range(start, stop):
        physics.step(index * _BRAKE_STEP, _BRAKE_STEP)
        scalars = physics.scalars()
        rows.append([scalars[name] for name in ('coil_current', 'bar_axis_torque', 'bar_speed', 'bar_angle')])
    return np.array(rows)


def _check_spin_circuit(_results):
    """A: the coil on a netlist's source and resistor against its own voltage drive (a winding of the same total
    resistance). B: a voltage-controlled switch across the resistor closing inside a step (retakes): the identities of
    every accepted sub-step (motion, field balance, circuit work) and the run after a restored state."""
    checks = SubChecks()
    reference = _brake_physics('voltage')
    expected = _brake_run(reference, 0, _BRAKE_STEPS)
    resistance = 0.5 * reference.coils[0].resistance   # the winding's at twice the conductivity, the netlist's R1
    resistor = f'R1 a b {float(resistance)!r}'
    physics = _brake_physics('circuit', 2.0 * _BRAKE_SIGMA, resistor)
    values = _brake_run(physics, 0, _BRAKE_STEPS)
    for column, name in enumerate(('current', 'torque', 'speed', 'angle')):
        checks.add_error(name, float(np.abs(values[:, column] - expected[:, column]).max()
                                     / np.abs(expected[:, column]).max()), _BRAKE_SAME,
                         values=values[:, column].tolist(), reference=expected[:, column].tolist())
    checks.add_bound('braked', expected[-1, 2] / _BRAKE_RPM, _BRAKE_SLOWED)
    trials = physics.work_counters().get('motion_iterations', 0)
    checks.add('speeds_rejected', trials > _BRAKE_STEPS, trials)
    checks.add('one_circuit_step_per_step', len(physics.circuit.history) == _BRAKE_STEPS, len(physics.circuit.history))

    phase = math.radians(_BRAKE_PHASE) + 2.0 * math.pi * _BRAKE_FREQUENCY * _BRAKE_SWITCHING * _BRAKE_STEP
    switch = (f'S1 a b a 0 short\n.model short SW(RON={0.1 * resistance:.9g} ROFF=1e6 '
              f'VT={_BRAKE_VOLTAGE * math.sin(phase):.12g})')
    physics = _brake_physics('circuit', 2.0 * _BRAKE_SIGMA, f'{resistor}\n{switch}')
    before = int(_BRAKE_SWITCHING)
    _brake_run(physics, 0, before)
    saved = physics.solution_state()
    values = _brake_run(physics, before, _BRAKE_SWITCH_STEPS)
    scalars, rows = physics.scalars(), np.array(physics.step_recorders[0].rows)
    checks.add('retaken', physics.work_counters().get('sub_step_discarded_steps', 0) >= 1,
               physics.work_counters())
    times, step, omega, torque = rows.T
    checks.add_error('switch_landing', abs(times[before] / _BRAKE_STEP - _BRAKE_SWITCHING), 5e-3)
    checks.add('accepted_steps', len(rows) == len(physics.circuit.history) == _BRAKE_SWITCH_STEPS + 1, len(rows))
    initial = _BRAKE_RPM * 2.0 * math.pi / 60.0
    change = np.diff(np.concatenate(([initial], omega)))
    motion = _BRAKE_INERTIA * change / step + _BRAKE_DAMPING * omega + _BRAKE_LOAD - torque
    checks.add_error('equation_of_motion', float(np.abs(motion).max() / np.abs(torque).max()), _BRAKE_SAME)
    supplied = scalars['input_energy']
    checks.add_error('field_balance', abs(scalars['energy_balance_error']) / abs(supplied), _BRAKE_BALANCE)
    kinetic = 0.5 * _BRAKE_INERTIA * initial ** 2
    checks.add_error('motion_balance', abs(scalars['bar_motion_dissipation']
                                           - 0.5 * _BRAKE_INERTIA * float(change @ change)) / kinetic, _BRAKE_SAME)
    _, voltage, _ = physics.circuit.series('V(b)')
    _, current, _ = physics.circuit.series('I(X1)')
    work = float(np.sum(step * (voltage - physics.coils[0].resistance * current) * current))
    checks.add_error('circuit_work', abs(work - supplied) / abs(supplied), _BRAKE_SAME, work=work, supplied=supplied)
    physics.restore_solution(saved)
    again = _brake_run(physics, before, _BRAKE_SWITCH_STEPS)
    checks.add_error('restored', float((np.abs(again - values).max(axis=0) / np.abs(values).max(axis=0)).max()),
                     _BRAKE_SAME)
    checks.add_error('restored_balance', abs(physics.scalars()['energy_balance_error']) / abs(supplied),
                     _BRAKE_BALANCE)
    checks.add('restored_history', len(physics.circuit.history) == _BRAKE_SWITCH_STEPS + 1,
               len(physics.circuit.history))
    return checks.result(sub_steps=times.tolist(), speeds=(omega * 60.0 / (2.0 * math.pi)).tolist(),
                         torques=torque.tolist(), trials=trials)


# ---- magnetic_transient_3d_spin_field (scripted) ----
# Kuhn cubes of 1 mm: a 2 x 2 mm bar along z in the middle of a 6 x 6 mm window, two cells high. 'held': through a
# window two cells high, its ends on the insulation faces that hold the applied field (the lift enters its motion term);
# 'infinite' / 'exterior': inside a window six cells high, whose outer cells are the infinite elements / its faces open
_FIELD_CELL, _FIELD_WIDTH, _FIELD_HEIGHT = 1e-3, 6, {'held': 2, 'infinite': 6, 'exterior': 6}   # m, cells, cells
_FIELD_B0 = 0.1                                       # T
_FIELD_STATIC = dict(sigma=1e6, step=0.1, rpm=1000.0, share=0.25, angle_tolerance=1e-7)   # Rm 5e-4; diffusion << step
_FIELD_ROTATING = dict(sigma=5.8e7, step=5e-5, rpm=0.0, share=0.3, angle_tolerance=1e-8, frequency=1e3)   # Rm ~ 2
#                                                       share: step x (low-Rm drag / omega) / inertia
_FIELD_STEPS = 4
_FIELD_DECAY = 1e-3                                   # O(mu0 sigma w^2 (omega, 1 / step)) x the mesh's asymmetry
_FIELD_SAME = 1e-6                                    # one linear system built twice; the speeds within 3e-8
_FIELD_BALANCE = 1e-7                                 # |energy_balance_error| / (stored + eddy energy): solve rounding
_FIELD_SPUN = 0.05                                    # share of the field's speed reached at least (~0.2 expected)


def _field_physics(kind, sigma, step, rpm, share, angle_tolerance, frequency=None, dynamics='dynamic',
                   time_scheme='backward_euler', stabilization='none'):
    """The bar (linear elements) in B0 x (frequency None) or in B0 turning about +z from +x at `frequency`."""
    from ...core.constants import FACES_3D
    from ...fem.mesh3d import structured_box_mesh
    from .solver_transient_fem3d import MagneticTransientFEMPhysics3D
    counts = (_FIELD_WIDTH, _FIELD_WIDTH, _FIELD_HEIGHT[kind])
    mesh = structured_box_mesh(*(np.arange(count + 1) * _FIELD_CELL for count in counts))
    cells = np.floor(mesh.centroids() / _FIELD_CELL).astype(int)
    low = np.array([(count - 2) // 2 for count in counts])
    bar = ((cells >= low) & (cells < low + 2)).all(axis=1)
    physics = MagneticTransientFEMPhysics3D(_conducting_domain(mesh, np.where(bar, sigma, 0.0)), step,
                                            discretization='linear', time_scheme=time_scheme)
    centre = [0.5 * count * _FIELD_CELL for count in counts]
    if kind == 'infinite':
        physics.set_infinite_elements(((cells == 0) | (cells == np.array(counts) - 1)).any(axis=1), 'cartesian',
                                      centre)
    elif kind == 'exterior':
        physics.set_bem_exterior(FACES_3D)
    if frequency is None:
        physics.add_external_field('field', (_FIELD_B0, 0.0, 0.0))
    else:
        physics.add_external_field('field_x', (_FIELD_B0, 0.0, 0.0), 'sine', frequency, 90.0)
        physics.add_external_field('field_y', (0.0, _FIELD_B0, 0.0), 'sine', frequency, 0.0)
    motion = {}
    if dynamics == 'dynamic':
        motion = {'dynamics': dynamics, 'inertia': step * _field_drag(sigma) / share,
                  'angle_tolerance': angle_tolerance}
    physics.add_moving_conductor('bar', bar, 'rotation', axis=(0.0, 0.0, 1.0), centre=centre, speed=rpm,
                                 check_invariance=False, stabilization=stabilization, **motion)
    physics.finalize()
    return physics


def _field_drag(sigma):
    """Low-Rm drag torque / omega [N m s] of the bar between the held faces: sigma B0^2 L w^4 / 12."""
    width = length = 2.0 * _FIELD_CELL
    return sigma * _FIELD_B0 ** 2 * length * width ** 4 / 12.0


_FIELD_COLUMNS = ('bar_axis_torque', 'bar_power', 'eddy_loss', 'energy', 'input_energy', 'mechanical_energy')


def _field_run(physics, start, stop, speeds=None):
    """(speeds [rpm], _FIELD_COLUMNS) after each of the steps start .. stop - 1; speeds: prescribed ones per step (a
    new build each)."""
    rows, reached = [], []
    region, step = physics.moving[0], physics.time_step
    for index in range(start, stop):
        if speeds is not None:
            region.speed = speeds[index]
            physics._host_dirty = True
        physics.step(index * step, step)
        scalars = physics.scalars()
        rows.append([scalars[name] for name in _FIELD_COLUMNS])
        reached.append(region.speed)
    return np.array(reached), np.array(rows)


def _check_spin_field(_results):
    """Static field on the held faces: omega falls by 1 / (1 + share) per step (backward Euler on J d omega/dt = -k
    omega, v x B0 alone: J_z = -sigma omega B0 x; from the second step on, the first carries the field's switch-on), so
    does T = -k omega. Rotating field, per way of applying it: the bar is dragged along; every accepted step is the step
    of a prescribed speed at the speed found (its operator, lift and loads built anew); J d omega/dt = T; the field
    balance closes; held faces: a restored state runs on alike."""
    checks = SubChecks()
    rpm = 2.0 * math.pi / 60.0
    physics = _field_physics('held', **_FIELD_STATIC)
    checks.add('lift_in_the_motion_term', physics._lift_moves)   # (its ends hold lift rows: set at the build)
    speeds, rows = _field_run(physics, 0, _FIELD_STEPS)
    ratio = 1.0 / (1.0 + _FIELD_STATIC['share'])
    checks.add_error('static_decay', float(np.abs(speeds[1:] / speeds[:-1] / ratio - 1.0).max()), _FIELD_DECAY,
                     speeds=speeds.tolist())
    torque = -_field_drag(_FIELD_STATIC['sigma']) * rpm * speeds
    checks.add_error('static_torque', float(np.abs(rows[1:, 0] / torque[1:] - 1.0).max()), _FIELD_DECAY)

    synchronous = 60.0 * _FIELD_ROTATING['frequency']
    details = {}
    for kind in _FIELD_HEIGHT:
        settings = dict(_FIELD_ROTATING, time_scheme='bdf2', stabilization='streamline')
        physics = _field_physics(kind, **settings)
        speeds, rows = _field_run(physics, 0, 1)
        saved = physics.solution_state()
        later = _field_run(physics, 1, _FIELD_STEPS)
        speeds, rows = np.concatenate((speeds, later[0])), np.concatenate((rows, later[1]))
        scalars = physics.scalars()
        checks.add(f'{kind}_spun_up', _FIELD_SPUN * synchronous < speeds[-1] < synchronous, float(speeds[-1]))
        checks.add_error(f'{kind}_balance', abs(scalars['energy_balance_error'])
                         / (abs(scalars['energy']) + abs(scalars['eddy_energy'])), _FIELD_BALANCE)
        change = np.diff(np.concatenate(([0.0], speeds))) * rpm
        motion = physics.moving[0].mechanics.inertia * change / physics.time_step - rows[:, 0]
        scale = np.abs(rows).max(axis=0)
        checks.add_error(f'{kind}_equation_of_motion', float(np.abs(motion).max() / scale[0]), _FIELD_SAME)
        reference = _field_physics(kind, **settings, dynamics='prescribed')
        _, expected = _field_run(reference, 0, _FIELD_STEPS, speeds)
        errors = np.abs(rows - expected).max(axis=0) / np.abs(expected).max(axis=0)
        checks.add_error(f'{kind}_prescribed', float(errors.max()), _FIELD_SAME,
                         errors=dict(zip(_FIELD_COLUMNS, errors.tolist())))
        details[kind] = {'speeds': speeds.tolist(), 'torques': rows[:, 0].tolist(),
                         'trials': physics.work_counters().get('motion_iterations', 0)}
        if kind == 'held':
            physics.restore_solution(saved)
            again, repeated = _field_run(physics, 1, _FIELD_STEPS)
            checks.add_error('restored', max(float(np.abs(again - speeds[1:]).max() / np.abs(speeds).max()),
                                             float((np.abs(repeated - rows[1:]).max(axis=0) / scale).max())),
                             _FIELD_SAME)
    return checks.result(**details)


# ---- magnetic_transient_3d_slide_field (scripted) ----
# Kuhn cubes of 1 mm, 4 x 4 x 4: a slab through the window along x and y, the two middle cells high, in B0 z held on the
# insulation faces, moving along x: v x B0 = -v B0 y drives J = sigma v x B0 onto the held y faces (the electrodes,
# joined at infinity), so F = -k v with k = sigma B0^2 V of the slab's volume V in the window. 'half': the upper half on
# the mirror plane z_lo (perfect magnetic conductor, B normal to it), the motion parallel to it
_SLIDE_CELL, _SLIDE_CELLS = 1e-3, {'full': (4, 4, 4), 'half': (4, 4, 2)}      # m, cells
_SLIDE_SLAB = {'full': (1, 3), 'half': (0, 1)}                                # cells: its z layers
_SLIDE_SIGMA, _SLIDE_B0, _SLIDE_SPEED = 1e6, 0.1, 0.2                         # S/m, T, m/s: Rm = mu0 sigma v L = 1e-3
_SLIDE_VOLUME = 4e-3 * 4e-3 * 2e-3                                            # m^3, the whole slab
_SLIDE_DRAG = _SLIDE_SIGMA * _SLIDE_B0 ** 2 * _SLIDE_VOLUME                   # N s/m: k
_SLIDE_STEP, _SLIDE_STEPS = 0.1, 4                                            # s (diffusion: mu0 sigma h^2 ~ 5 us)
_SLIDE_MASS, _SLIDE_DAMPING = 4.0 * _SLIDE_STEP * _SLIDE_DRAG, 0.5 * _SLIDE_DRAG   # kg (dt k / m = 1 / 4), N s/m
# full: braked from _SLIDE_SPEED against a load; half: from rest, pulled along -x by a negative load
_SLIDE_RUNS = {'full': {'velocity': (_SLIDE_SPEED, 0.0, 0.0), 'load': 0.1 * _SLIDE_DRAG * _SLIDE_SPEED},
               'half': {'direction': (-2.0, 0.0, 0.0), 'load': -_SLIDE_DRAG * _SLIDE_SPEED}}
_SLIDE_CLOSED = 1e-3                    # O(Rm^2), O(diffusion time / step): ~1e-5 expected, uncalibrated
_SLIDE_SAME = 1e-6                      # identities: the speed loop's tolerance / step is 5e-9 of the speed
_SLIDE_BALANCE = 1e-7                   # |energy_balance_error| / (stored + eddy energy): solve rounding
_SLIDE_COLUMNS = ('speed', 'position', 'force', 'power', 'force_x', 'motion_dissipation')


def _slide_physics(kind, load, velocity=(0.0, 0.0, 0.0), direction=(0.0, 0.0, 0.0)):
    """The slab in B0 z (linear elements, backward Euler), finalised."""
    from ...fem.mesh3d import structured_box_mesh, window_faces
    from .solver_transient_fem3d import MagneticTransientFEMPhysics3D
    mesh = structured_box_mesh(*(np.arange(count + 1) * _SLIDE_CELL for count in _SLIDE_CELLS[kind]))
    layer = np.floor(mesh.centroids()[:, 2] / _SLIDE_CELL).astype(int)
    slab = (layer >= _SLIDE_SLAB[kind][0]) & (layer < _SLIDE_SLAB[kind][1])
    physics = MagneticTransientFEMPhysics3D(_conducting_domain(mesh, np.where(slab, _SLIDE_SIGMA, 0.0)), _SLIDE_STEP,
                                            discretization='linear', time_scheme='backward_euler')
    if kind == 'half':
        physics.set_mirror_faces({'z_lo': 1})
        physics.set_boundary(window_faces(mesh, 'z_lo'), 'perfect_magnetic_conductor')
    physics.add_external_field('field', (0.0, 0.0, _SLIDE_B0))
    physics.add_moving_conductor('slab', slab, 'translation', velocity=velocity, direction=direction,
                                 dynamics='dynamic', mass=_SLIDE_MASS, damping=_SLIDE_DAMPING,
                                 load=lambda time, v, x: load, position_tolerance=1e-10)
    physics.finalize()
    return physics


def _slide_run(physics, start, stop):
    """_SLIDE_COLUMNS of the slab after each of the steps start .. stop - 1."""
    rows = []
    for index in range(start, stop):
        physics.step(index * _SLIDE_STEP, _SLIDE_STEP)
        scalars = physics.scalars()
        rows.append([scalars[f'slab_{name}'] for name in _SLIDE_COLUMNS])
    return np.array(rows)


def _check_slide_field(_results):
    """Per run: m dv/dt = -(k + b) v - F_load by backward Euler, v_n+1 = (v_n - dt F_load / m) / (1 + dt (k + b) / m),
    and F = -k v (both from the second step on, the first carries the field's switch-on), of the whole slab in the half
    model too; the equation of motion with the reported force, the power, the position, the motion dissipation and the
    field balance at every step. Half: a restored state runs on alike; a motion normal to the mirror plane is refused
    from rest. The line of motion: none given, a velocity off the direction."""
    from .motion3d import translation_start
    checks = SubChecks()
    details = {}
    for kind, run in _SLIDE_RUNS.items():
        physics = _slide_physics(kind, **run)
        rows = _slide_run(physics, 0, 1)
        saved = physics.solution_state()
        rows = np.concatenate((rows, _slide_run(physics, 1, _SLIDE_STEPS)))
        speed, position, force, power, force_x, dissipation = rows.T
        scalars = physics.scalars()
        initial = _SLIDE_SPEED if 'velocity' in run else 0.0
        before = np.concatenate(([initial], speed[:-1]))
        share = _SLIDE_STEP / _SLIDE_MASS
        expected = (before - share * run['load']) / (1.0 + share * (_SLIDE_DRAG + _SLIDE_DAMPING))
        checks.add_error(f'{kind}_speed', float(np.abs(speed / expected - 1.0)[1:].max()), _SLIDE_CLOSED,
                         speeds=speed.tolist(), expected=expected.tolist())
        checks.add_error(f'{kind}_force', float(np.abs(force / (-_SLIDE_DRAG * speed) - 1.0)[1:].max()), _SLIDE_CLOSED)
        scale = float(np.abs(force).max())
        motion = (speed - before) / share + _SLIDE_DAMPING * speed + run['load'] - force
        checks.add_error(f'{kind}_equation_of_motion', float(np.abs(motion).max()) / scale, _SLIDE_SAME)
        sense = 1.0 if 'velocity' in run else -1.0
        checks.add_error(f'{kind}_direction', float(np.abs(force_x - sense * force).max()) / scale, _SLIDE_SAME)
        checks.add_error(f'{kind}_power', float(np.abs(power - force * speed).max() / np.abs(power).max()), _SLIDE_SAME)
        checks.add_error(f'{kind}_position', float(np.abs(position / (_SLIDE_STEP * np.cumsum(speed)) - 1.0).max()),
                         _SLIDE_SAME)
        lost = 0.5 * _SLIDE_MASS * float(np.sum((speed - before) ** 2))
        checks.add_error(f'{kind}_motion_balance', abs(dissipation[-1] - lost)
                         / (0.5 * _SLIDE_MASS * float(np.abs(speed).max()) ** 2), _SLIDE_SAME)
        checks.add_error(f'{kind}_field_balance', abs(scalars['energy_balance_error'])
                         / (abs(scalars['energy']) + abs(scalars['eddy_energy'])), _SLIDE_BALANCE)
        details[kind] = {'speeds': speed.tolist(), 'forces': force.tolist(),
                         'trials': physics.work_counters().get('motion_iterations', 0)}
        if kind == 'half':
            physics.restore_solution(saved)
            again = _slide_run(physics, 1, _SLIDE_STEPS)
            checks.add_error('restored', float((np.abs(again - rows[1:]).max(axis=0) / np.abs(rows).max(axis=0)).max()),
                             _SLIDE_SAME)

    def refusal(function, *arguments, **keywords):
        try:
            function(*arguments, **keywords)
        except ValueError as exc:
            return str(exc)
        return ''

    message = refusal(_slide_physics, 'half', 0.0, direction=(0.0, 0.0, 1.0))
    checks.add('motion_normal_to_the_plane_refused', 'would not move with it' in message, message)
    message = refusal(translation_start, (0.0, 0.0, 0.0))
    checks.add('no_line_refused', 'direction_x' in message, message)
    message = refusal(translation_start, (1.0, 0.0, 0.0), (1.0, 1.0, 0.0))
    checks.add('velocity_off_the_line_refused', 'not along the direction' in message, message)
    return checks.result(**details)


# ---- magnetic_transient_3d_spin_periodic (scripted) ----
# Kuhn cubes of 1 mm, four high: a conducting layer on z_lo (perfect magnetic conductor), a gap, a magnet layer with
# B_r = +-B z, air under the insulation face z_hi. 'pole' / 'pair': a plate through the window along x (and y, onto the
# insulation faces) below one magnet pole, 2 cubes long, tied antiperiodically / below a pole pair, 4 long, periodic;
# both are 8 cubes of one row (cells 4 / 2), and z_lo is a mirror plane. 'sector': one pole of four of a disc (3 x 3
# cubes drawn, not round: check_invariance off, the identities hold for any body) about the window's z edge, y_lo
# antiperiodic onto x_lo; z_lo is no mirror plane there (a sector joins none)
_PERIOD_CELL, _PERIOD_LAYERS = 1e-3, 4                                          # m, cells
_PERIOD_SIZES = {'pole': (2, 2), 'pair': (4, 2), 'sector': (4, 4)}              # cells along x and y
_PERIOD_COPIES = {'pole': 4, 'pair': 2, 'sector': 4}
_PERIOD_REMANENCE, _PERIOD_SIGMA, _PERIOD_STEP, _PERIOD_STEPS = 1.0, 3e7, 2e-5, 3   # T, S/m, s
_PERIOD_SPEED = {'row': 10.0, 'sector': 30000.0}   # m/s, rpm (~13 m/s at the corner): Pe ~ 0.4, Rm ~ 0.4 per cell
# whole machine: mass [kg] / inertia [kg m^2] (step x the guessed drag per speed ~ 1/4 of it), damping, load
_PERIOD_MOTION = {'row': (1.5e-6, 2e-4, 5e-3), 'sector': (5e-12, 1e-10, 5e-6)}
_PERIOD_SAME = 1e-6                     # identities and one discrete problem solved in two windows (uncalibrated)
_PERIOD_BALANCE = 1e-7                  # |energy_balance_error| / (stored + eddy energy): solve rounding
_PERIOD_DRAG = 1e-2                     # least share of the momentum the field takes in one step (~0.2 expected)
_PERIOD_COLUMNS = ('speed', 'load', 'power', 'drawn', 'mechanical_power', 'kinetic_energy', 'friction_energy',
                   'load_energy', 'motion_dissipation', 'mechanical_energy', 'eddy_energy', 'energy')


def _period_physics(kind, **motion):
    """The plate or the disc's pole (linear elements, backward Euler) by its equation of motion, finalised; motion:
    add_moving_conductor keywords in place of the run's own."""
    from ...fem.mesh3d import structured_box_mesh, window_faces
    from .periodic import periodic_condition
    from .solver_transient_fem3d import MagneticTransientFEMPhysics3D
    counts = (*_PERIOD_SIZES[kind], _PERIOD_LAYERS)
    mesh = structured_box_mesh(*(np.arange(count + 1) * _PERIOD_CELL for count in counts))
    cells = np.floor(mesh.centroids() / _PERIOD_CELL).astype(int)
    sector = kind == 'sector'
    inside = (cells[:, :2] < 3).all(axis=1) if sector else np.ones(mesh.n_elements, dtype=bool)
    plate = inside & (cells[:, 2] == 0)
    sign = np.where(sector | (cells[:, 0] < _PERIOD_SIZES['pole'][0]), 1.0, -1.0)
    domain = _conducting_domain(mesh, np.where(plate, _PERIOD_SIGMA, 0.0))
    domain.materials.add_properties({'remanence_z': 0.0})
    domain.materials.assign('remanence_z', None, np.where(inside & (cells[:, 2] == 2), _PERIOD_REMANENCE * sign,
                                                          0.0).astype(np.float32))
    physics = MagneticTransientFEMPhysics3D(domain, _PERIOD_STEP, discretization='linear',
                                            time_scheme='backward_euler')
    if not sector:
        physics.set_mirror_faces({'z_lo': 1})
    values = {'source_face': 'y_lo' if sector else 'x_lo', 'periodicity': 'periodic' if kind == 'pair' else
              'antiperiodic', 'transform': 'rotation' if sector else 'translation', 'cells': _PERIOD_COPIES[kind],
              'sector_angle': 90.0, 'axis': 'z'}
    physics.add_periodic_condition(periodic_condition('cut', ['x_lo' if sector else 'x_hi'], values, mesh.window))
    physics.set_boundary(window_faces(mesh, 'z_lo'), 'perfect_magnetic_conductor')
    inertia, damping, load = _PERIOD_MOTION['sector' if sector else 'row']
    if not motion:
        motion = ({'motion': 'rotation', 'speed': _PERIOD_SPEED['sector'], 'inertia': inertia,
                   'check_invariance': False, 'angle_tolerance': 1e-9} if sector else
                  {'motion': 'translation', 'velocity': (_PERIOD_SPEED['row'], 0.0, 0.0), 'mass': inertia})
    physics.add_moving_conductor('plate', plate, dynamics='dynamic', damping=damping,
                                 load=lambda time, speed, place: load, **motion)
    physics.finalize()
    return physics


def _check_spin_periodic(_results):
    """Pole against pole pair: one row of 8 cubes, so the same speeds, whole-machine load, powers and energies. Every
    run: the equation of motion with the reported load on the whole-machine mass / inertia; the region's power = load x
    speed = mechanical_power (the window total, whose copies are counted apart); the load = copies x the drawn window's
    Lorentz total; the motion dissipation; the field balance. A spin across the row's cut is refused from rest; the
    copies of a region off the cuts: those of a sector whose axis it spins about, none of a row."""
    from .motion3d import joined_copies
    checks = SubChecks()
    runs = {}
    for kind, copies in _PERIOD_COPIES.items():
        physics = _period_physics(kind)
        sector = kind == 'sector'
        unit = 2.0 * math.pi / 60.0 if sector else 1.0
        rename = {'load': 'plate_axis_torque' if sector else 'plate_force',
                  'drawn': 'plate_torque_z' if sector else 'plate_force_x',
                  **{name: name for name in ('mechanical_power', 'mechanical_energy', 'eddy_energy', 'energy')}}
        rows = []
        for index in range(_PERIOD_STEPS):
            physics.step(index * _PERIOD_STEP, _PERIOD_STEP)
            scalars = physics.scalars()
            rows.append([scalars[rename.get(name, f'plate_{name}')] for name in _PERIOD_COLUMNS])
        runs[kind] = np.array(rows)
        values = dict(zip(_PERIOD_COLUMNS, runs[kind].T))
        speed, load, power = unit * values['speed'], values['load'], values['power']
        inertia, damping, resisting = _PERIOD_MOTION['sector' if sector else 'row']
        initial = unit * _PERIOD_SPEED['sector' if sector else 'row']
        change = np.diff(np.concatenate(([initial], speed)))
        scale = float(np.abs(load).max())
        checks.add_bound(f'{kind}_drag', scale * _PERIOD_STEP / (inertia * initial), _PERIOD_DRAG, at_least=True)
        motion = inertia * change / _PERIOD_STEP + damping * speed + resisting - load
        checks.add_error(f'{kind}_equation_of_motion', float(np.abs(motion).max()) / scale, _PERIOD_SAME)
        size = float(np.abs(power).max())
        checks.add_error(f'{kind}_power', float(np.abs(power - load * speed).max()) / size, _PERIOD_SAME)
        checks.add_error(f'{kind}_window_power', float(np.abs(values['mechanical_power'] - power).max()) / size,
                         _PERIOD_SAME)
        checks.add_error(f'{kind}_copies', float(np.abs(copies * values['drawn'] - load).max()) / scale, _PERIOD_SAME)
        checks.add_error(f'{kind}_motion_balance', abs(values['motion_dissipation'][-1]
                                                       - 0.5 * inertia * float(change @ change))
                         / (0.5 * inertia * initial ** 2), _PERIOD_SAME)
        checks.add_error(f'{kind}_field_balance', abs(scalars['energy_balance_error'])
                         / (abs(scalars['energy']) + abs(scalars['eddy_energy'])), _PERIOD_BALANCE)
        off = joined_copies(physics.moving[0], physics.domain.mesh.points, physics._periodic_conditions, set())
        checks.add(f'{kind}_off_the_cuts', off == (copies if sector else 1), off)
    whole = [index for index, name in enumerate(_PERIOD_COLUMNS) if name != 'drawn']
    errors = (np.abs(runs['pole'] - runs['pair']).max(axis=0) / np.abs(runs['pair']).max(axis=0))[whole]
    checks.add_error('pole_against_pair', float(errors.max()), _PERIOD_SAME,
                     errors=dict(zip([_PERIOD_COLUMNS[index] for index in whole], errors.tolist())))
    message = ''
    try:
        _period_physics('pole', motion='rotation', inertia=1.0, check_invariance=False)
    except ValueError as exc:
        message = str(exc)
    checks.add('spin_across_the_cut_refused', 'is not repeated by the cut' in message, message)
    return checks.result(speeds={kind: rows[:, 0].tolist() for kind, rows in runs.items()},
                         loads={kind: rows[:, 1].tolist() for kind, rows in runs.items()})


TRANSIENT_3D_MOTION_CASES = (
    SelfTestCase(
        name='magnetic_transient_3d_spinning_bar_drag',
        label='Magnetic fields transient 3D: drag torque on a bar spinning in a transverse field',
        description=(f'A {_SPIN_SIGMA:g} S/m square bar (3 x 3 mm, along z through the window, ends on the insulation '
                     f'faces, Kuhn cubes of {_SPIN_CELL * 1e3:g} mm) spinning at {_SPIN_RPM:g} rpm about its axis '
                     '(moving_conductor, Eulerian) in H_x = '
                     f'{_SPIN_FIELD:g} A/m applied on y_lo / y_hi from t = 0+; {_SPIN_STEPS} steps of '
                     f'{_SPIN_STEP:g} s, gauge {_QUIET_GAUGE:g}; linear elements with backward Euler and quadratic '
                     'with BDF2. Axis torque against the low-Rm closed form -sigma omega B0^2 L w^4 / 12 '
                     f'({_SPIN_TORQUE_TOLERANCE:g}), power = omega torque = mechanical_power '
                     f'({_SPIN_IDENTITY_TOLERANCE:g}), eddy_loss = -power ({_SPIN_LOSS_TOLERANCE:g}), '
                     f'|energy_balance_error| / eddy_energy ({_SPIN_BALANCE_TOLERANCE:g}).'),
        specs=_spin_runs, check=_check_spin),
    SelfTestCase(
        name='magnetic_transient_3d_streamline_weight',
        label='Magnetic fields transient 3D: moving-conductor streamline term against its closed form (no run)',
        description=('Function level (compute-light, no run): motion3d.upwind_weight against coth Pe - 1 / Pe at Pe '
                     f'{", ".join(f"{value:g}" for value in _STREAM_UPWIND_PECLET)} ({_STREAM_UPWIND_TOLERANCE:g}); '
                     'motion3d.streamline_blocks on one skewed tetrahedron, Nedelec degree 1 and 2, mu_r '
                     f'{_STREAM_MU_R:g}, anisotropic sigma, a translation at Pe {_STREAM_PECLET["translation"]:g} and '
                     f'a rotation at Pe {_STREAM_PECLET["rotation"]:g}: the energy a^T K a of the exact interpolant of '
                     'a uniform B against int B . N B dV, N = nu_a (|v|^2 I - v v^T) / |v|_max^2, nu_a = xi(Pe) '
                     'sigma_max |v|_max h / 2 integrated by hand (scale and sign of the artificial reluctivity), '
                     'zero for B along a translation velocity, and the block symmetric '
                     f'({_STREAM_BLOCK_TOLERANCE:g}).'),
        specs=lambda: {}, check=_check_streamline),
    SelfTestCase(
        name='magnetic_transient_3d_invariance_refusal',
        label='Magnetic fields transient 3D: moving-conductor invariance refusal (no run)',
        description=('Function level (compute-light, no run): motion3d.refuse_variant_region, which every moving '
                     'conductor self-test and example switches off (check_invariance), on a 16 x 16 x 4 Kuhn box of '
                     '0.5 mm cubes holding a 5 x 5 mm square bar along z through the window (touching z_lo / z_hi). '
                     'Pass / fail: rotating the bar about its own axis is refused (its corners sweep about two cells '
                     'out of it, beyond the one-layer tolerance), so is an anisotropic sigma across the axis; '
                     'translating along the bar passes (an infinite slab direction), translating across it is '
                     'refused (it would leave through x_hi, which it does not reach).'),
        specs=lambda: {}, check=_check_invariance),
    SelfTestCase(
        name='magnetic_transient_3d_spin_circuit',
        label='Magnetic fields transient 3D: bar braked by a coil on an external circuit, speed from its inertia',
        description=(f'CPU, scripted: a copper bar (4 x 2 x 2 mm on Kuhn cubes of {_BRAKE_CELL * 1e3:g} mm, '
                     f'check_invariance off) in the hole of a {_BRAKE_TURNS}-turn coil, dynamics dynamic from '
                     f'{_BRAKE_RPM:g} rpm against a friction and a constant load; linear elements, backward Euler. A '
                     f'{_BRAKE_VOLTAGE:g} V sine source of a netlist through a resistor against the same coil with its '
                     'own voltage drive and a winding of the same total resistance: current, torque, speed and angle '
                     f'over {_BRAKE_STEPS} steps ({_BRAKE_SAME:g} of their peaks, uncalibrated). A voltage-controlled '
                     'switch across the resistor that closes inside a step (retaken to land there): each accepted '
                     'sub-step fulfils J d omega/dt = T - b omega - T_load, the field balance closes '
                     f'({_BRAKE_BALANCE:g} of the input energy), the motion dissipation is the sum of J (d omega)^2 / '
                     '2, the circuit\'s work on the coil less R I^2 is the input energy, and a run after a restored '
                     'state ends the same.'),
        specs=lambda: {}, check=_check_spin_circuit, max_wall_time=120.0),
    SelfTestCase(
        name='magnetic_transient_3d_spin_field',
        label='Magnetic fields transient 3D: bar braked and spun up by applied fields, speed from its inertia',
        description=(f'CPU, scripted: a 2 x 2 x 2 mm bar on Kuhn cubes of {_FIELD_CELL * 1e3:g} mm (linear elements, '
                     'check_invariance off) spinning about its axis z by its equation of motion in external_field '
                     f'features of {_FIELD_B0:g} T, {_FIELD_STEPS} steps each. A static transverse field held on the '
                     'insulation faces, which the bar\'s ends touch: the speed falls by 1 / (1 + dt k / J) per step '
                     'and T = -k omega with k = sigma B0^2 L w^4 / 12 (the sign and size of v x B0, '
                     f'{_FIELD_DECAY:g}, uncalibrated). A field turning at {_FIELD_ROTATING["frequency"]:g} Hz (two in '
                     'quadrature; BDF2, streamline stabilization, Rm ~ 2) from rest, held on those faces, beside '
                     'infinite elements and beside a BEM exterior: the bar is dragged along, each step equals that of '
                     f'a prescribed conductor at the speed found, built anew ({_FIELD_SAME:g}), fulfils J d omega/dt = '
                     f'T, the field balance closes ({_FIELD_BALANCE:g}), and a run after a restored state ends the '
                     'same.'),
        specs=lambda: {}, check=_check_spin_field, max_wall_time=120.0),
    SelfTestCase(
        name='magnetic_transient_3d_slide_field',
        label='Magnetic fields transient 3D: slab braked and pulled through an applied field, speed from its mass',
        description=(f'CPU, scripted: a {_SLIDE_SIGMA:g} S/m slab through the window (4 x 4 x 2 mm on Kuhn cubes of '
                     f'{_SLIDE_CELL * 1e3:g} mm, linear elements, backward Euler) translating along x by its equation '
                     f'of motion in an external_field of {_SLIDE_B0:g} T along z held on the insulation faces, '
                     f'{_SLIDE_STEPS} steps with friction and a constant load. F = -k v with k = sigma B0^2 V and '
                     'm dv/dt = -(k + b) v - F_load by backward Euler (the sign and size of the force and of v x B0, '
                     f'{_SLIDE_CLOSED:g}, uncalibrated): the whole slab from {_SLIDE_SPEED:g} m/s, and half of it on a '
                     'mirror plane parallel to the motion from rest along -x, with the same whole-slab force and mass. '
                     f'Equation of motion, power = F v, position, motion dissipation ({_SLIDE_SAME:g}), field balance '
                     f'({_SLIDE_BALANCE:g}), a run after a restored state; refused: a motion normal to the plane, no '
                     'line of motion, a velocity off the direction.'),
        specs=lambda: {}, check=_check_slide_field, max_wall_time=60.0),
    SelfTestCase(
        name='magnetic_transient_3d_spin_periodic',
        label='Magnetic fields transient 3D: plate and disc braked by magnets in one cell / sector of the machine',
        description=(f'CPU, scripted: a {_PERIOD_SIGMA:g} S/m layer below magnets of {_PERIOD_REMANENCE:g} T, by its '
                     f'equation of motion with friction and load, {_PERIOD_STEPS} steps of {_PERIOD_STEP:g} s (Kuhn '
                     f'cubes of {_PERIOD_CELL * 1e3:g} mm, linear elements, backward Euler). A plate along x on a '
                     'mirror plane, drawn as one antiperiodic pole (4 cells) and as a periodic pole pair (2 cells) of '
                     'one row: the same speeds, force, power and energies of the whole row, with one mass. One '
                     'antiperiodic pole of four of a disc about the window edge. Each: the equation of motion with '
                     'the reported whole-machine force / torque, power = load x speed = mechanical_power, load = '
                     f'copies x the drawn Lorentz total, motion dissipation ({_PERIOD_SAME:g}), field balance '
                     f'({_PERIOD_BALANCE:g}), all uncalibrated; a spin the cut does not repeat is refused from rest.'),
        specs=lambda: {}, check=_check_spin_periodic, max_wall_time=60.0),
)
