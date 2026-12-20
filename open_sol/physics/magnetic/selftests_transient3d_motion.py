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
(_check_invariance: refuse_variant_region on a small Kuhn box mesh, no run). Registered by definition_transient3d."""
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
)
