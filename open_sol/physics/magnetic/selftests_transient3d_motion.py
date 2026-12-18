"""Self-test of the moving conductors of magnetic_fields_transient_3d (motion3d, Eulerian): a conducting square bar
along z (ends on the insulation faces z_lo / z_hi, the electrodes joined at infinity) spinning about its own axis in a
uniform transverse field B0 x (H_x applied on y_lo / y_hi, perfect magnetic conductor on x_lo / x_hi). At low magnetic
Reynolds number v x B = -omega B0 (x - x_c) z drives J_z = -sigma omega B0 (x - x_c) (no net current, divergence-free,
the first-order reaction field adds no torque by the bar's x / y symmetry; the square bar is not invariant under
the rotation, so this is the drawn instant's answer: check_invariance off), so the drag torque about the axis is T =
-sigma omega B0^2 L w_y w_x^3 / 12, the mechanical power int v . (J x B) dV = omega T and the ohmic loss -omega T once
the field step has diffused in. Linear elements with backward Euler and quadratic with BDF2; the energy bookkeeping
(with the mechanical term) closes. Registered by definition_transient3d."""
import math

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
)
