"""Self-tests of the nonlinear magnet law (magnet_law.py), the initial Jiles-Atherton magnetisation and the power-law
superconductor (superconductor.py): the law itself against an independent scalar construction (no run), a magnetised
cylinder in magnetostatics on its 2D load line, irreversible demagnetisation by a reverse pulse in
magnetic_fields_transient (2D) and magnetic_fields_transient_3d against the recoil-line construction, B_r(T) of a
temperature expression at two temperatures, a pre-magnetised Jiles-Atherton layer in 3D against the scalar model
started from the same state, and the AC loss of a superconducting slab against a 1D power-law solution. Registered by
definition_magnetostatics, definition_transient and definition_transient3d (the case tuples below)."""
import math

from ...core.constants import MU0, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, float32_value
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           ParameterSpec, PhysicsSpec, RefinementSpec, SolverDefaultsSpec, StudySpec)
from .selftests import MAGNETOSTATICS_TYPE_NAME
from .selftests_3d import _box
from .selftests_transient import _scalar_value as _scalar_2d
from .selftests_transient import _spec as _spec_2d
from .selftests_transient3d import _SLAB_RANGE, _series, _slab_features
from .selftests_transient3d import _scalar_value as _scalar_3d
from .selftests_transient3d import _spec as _spec_3d

_PHYSICS = 'magnetic'
# the magnet of every case: NdFeB-like, the knee near the operating points (float32 values: what the arrays store)
_MAGNET = {'remanence': 1.2, 'mu_dc': 1.05, 'coercivity': 5e5, 'width': 5e4}


def _properties(axis='x', remanence=None, coercivity=None):
    """Material properties of the magnet along `axis` (remanence / coercivity: expressions or None for _MAGNET)."""
    return {'mu_dc': _MAGNET['mu_dc'], f'remanence_{axis}': _MAGNET['remanence'] if remanence is None else remanence,
            'magnet_coercivity': _MAGNET['coercivity'] if coercivity is None else coercivity,
            'magnet_knee_width': _MAGNET['width']}


class _Reference:
    """Independent scalar construction of the magnet law along its axis (no J_s: L = mu0 (mu_dc - 1) H): the knee
    amplitude J_a and centre H_k by bisection of J_a tanh(H_k / H_w) = B_r, J_a tanh((H_k - H_ci) / H_w) = L(H_ci);
    float32 parameters (the solver's)."""

    def __init__(self, remanence=None, coercivity=None):
        self.remanence = float32_value(_MAGNET['remanence'] if remanence is None else remanence)
        self.coercivity = float32_value(_MAGNET['coercivity'] if coercivity is None else coercivity)
        self.width = float32_value(_MAGNET['width'])
        self.chi = float32_value(_MAGNET['mu_dc']) - 1.0
        reversible = MU0 * self.chi * self.coercivity
        low, high = 0.0, math.atanh(reversible / self.remanence)
        for _ in range(200):   # tanh(u + H_ci / H_w) - (B_r / c) tanh(u), decreasing in u
            middle = 0.5 * (low + high)
            if math.tanh(middle + self.coercivity / self.width) - self.remanence / reversible * math.tanh(middle) > 0:
                low = middle
            else:
                high = middle
        self.knee = self.coercivity + self.width * 0.5 * (low + high)
        self.amplitude = self.remanence / math.tanh(self.knee / self.width)

    def knee_term(self, field) -> float:
        return math.tanh((field + self.knee) / self.width)

    def polarization(self, field, cap=1.0) -> float:
        return self.amplitude * min(self.knee_term(field), cap) + MU0 * self.chi * field

    def flux(self, field, cap=1.0) -> float:
        return MU0 * field + self.polarization(field, cap)

    def history(self, fields) -> tuple:
        """(B per field, final cap) along a sequence of applied H: each value on min(knee term, cap of the earlier
        values), the cap lowered after it (a static step per value)."""
        cap, flux = 1.0, []
        for field in fields:
            cap = min(cap, self.knee_term(field))
            flux.append(MU0 * field + self.amplitude * cap + MU0 * self.chi * field)
        return flux, cap


# ---- magnet_law_curve (no run) ----
_LAW_TOLERANCE = 1e-12          # J(0), J(-H_ci), knee parameters, recoil intercept: bisection / float64 round-off
_LAW_INVERSION_TOLERANCE = 1e-9   # H(B(H)) - H over H_ci
_LAW_FD_TOLERANCE = 1e-5        # tangent and dw/dB against central differences (step 1e-6 T)


def _check_law(results_by_name):
    """MagnetLaw (2 and 3 components) against _Reference: J(0) = B_r, J(-H_ci) = 0, J_a / H_k, the inversion H(B), the
    tangent and dw / dB = H against central differences (virgin and lowered caps, a saturating reversible part), the
    recoil line after a commit, a parameter change keeping the caps."""
    import numpy as np
    from .magnet_law import MagnetLaw
    reference = _Reference()
    values = [float32_value(_MAGNET[key]) for key in ('remanence', 'mu_dc', 'coercivity', 'width')]
    law = MagnetLaw(np.array([[values[0], 0.0]]), [values[1]], [values[2]], [values[3]], [0.0])
    checks = SubChecks()
    rows = np.array([0])
    remanence = float(law.polarization(np.array([0.0]), rows)[0][0])
    coercive = float(law.polarization(np.array([-values[2]]), rows)[0][0])
    checks.add_error('remanence', abs(remanence - reference.remanence) / reference.remanence, _LAW_TOLERANCE)
    checks.add_error('coercivity', abs(coercive) / reference.remanence, _LAW_TOLERANCE)
    checks.add_error('knee_parameters', max(abs(float(law.amplitude[0]) - reference.amplitude) / reference.amplitude,
                                            abs(float(law.knee[0]) - reference.knee) / reference.knee), _LAW_TOLERANCE)
    fields = np.linspace(-1.5 * values[2], 0.5 * values[2], 41)
    flux = np.array([reference.flux(field) for field in fields])
    inverted = law.field_along(flux[None, :], rows)[0]
    checks.add_error('inversion', float(np.abs(inverted - fields).max()) / values[2], _LAW_INVERSION_TOLERANCE)
    # a 3-component magnet, oblique axis, saturating reversible part (J_s 1.5 T), caps virgin and lowered
    axis = np.array([0.6, 0.8, 0.0])
    oblique = MagnetLaw(np.array([1.2 * axis, 1.2 * axis]), [1.08, 1.08], [6e5, 6e5], [4e4, 4e4], [1.5, 1.5])
    oblique.commit(np.array([1.0, 0.3]))
    points = np.array([[[0.9, 0.5, 0.1], [-0.2, 0.1, 0.3]], [[0.2, 0.4, -0.2], [-0.5, -0.3, 0.05]]])
    rows2 = np.array([0, 1])
    field, tangent, energy, _ = oblique.evaluate(rows2, points)
    step = 1e-6
    tangent_error = energy_error = 0.0
    for component in range(3):
        shift = np.zeros(3)
        shift[component] = step
        plus, _, energy_plus, _ = oblique.evaluate(rows2, points + shift, tangent=False)
        minus, _, energy_minus, _ = oblique.evaluate(rows2, points - shift, tangent=False)
        numeric = (plus - minus) / (2.0 * step)
        tangent_error = max(tangent_error, float(np.abs(numeric - tangent[..., :, component]).max()
                                                 / np.abs(tangent).max()))
        energy_error = max(energy_error, float(np.abs((energy_plus - energy_minus) / (2.0 * step)
                                                      - field[..., component]).max() / np.abs(field).max()))
    checks.add_error('tangent', tangent_error, _LAW_FD_TOLERANCE)
    checks.add_error('energy_gradient', energy_error, _LAW_FD_TOLERANCE)
    pulse = -0.9 * values[2]
    caps = law.caps_after(rows, np.array([[pulse]]))
    law.commit(caps)
    recoil = float(law.remanent_polarization()[0])
    expected = reference.amplitude * reference.knee_term(pulse)
    checks.add_error('recoil_remanence', abs(recoil - expected) / reference.remanence, _LAW_TOLERANCE)
    law.set_parameters(np.array([[1.1, 0.0]]), [values[1]], [values[2]], [values[3]], [0.0])
    kept = float(law.cap[0]) == float(caps[0])
    checks.add('parameter_change_keeps_cap', kept, float(law.cap[0]))
    return checks.result(amplitude=reference.amplitude, knee=reference.knee, recoil_remanence=recoil)


# ---- magnetostatics_magnet_load_line ----
_LL_HALF, _LL_RADIUS = 20e-3, 1e-3         # m: half side of the insulated square box, magnet cylinder radius
_LL_COARSE, _LL_FINE = 4e-3, 0.08e-3       # m: triangles away from / inside the magnet
# 2D demagnetising factor of a transversely magnetised cylinder inside a flux-excluding (A = 0) circle of radius L
_LL_FACTOR = 0.5 * (1.0 + (_LL_RADIUS / _LL_HALF) ** 2)
_LL_TOLERANCE = 1e-2   # P2 on curved elements, the square box taken as its inscribed circle ((R / L)^2 = 2.5e-3 shift)


def _load_line_spec():
    centre = {'cx': _LL_HALF, 'cy': _LL_HALF, 'r': _LL_RADIUS}
    return ModelSpec(
        title='Magnet load line: transversely magnetised cylinder (nonlinear magnet, magnetostatics)',
        domain=DomainSpec(size_x=2 * _LL_HALF, size_y=2 * _LL_HALF),
        geometry=[GeometrySpec('magnet', 'circle', centre)],
        materials=[MaterialSpec('ndfeb', properties=_properties(), selection=['magnet'])],
        physics=[PhysicsSpec(_PHYSICS, MAGNETOSTATICS_TYPE_NAME, settings={'discretization': 'quadratic',
                                                                           'nonlinear_tolerance': 1e-10})],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='nonuniform', dx=_LL_COARSE,
                         refinements=[RefinementSpec('magnet', _LL_FINE)])],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY),
        derived_values=[DerivedValueSpec('B_magnet', 'B_x', ['magnet'], 'mean'),
                        DerivedValueSpec('H_magnet', 'H_x', ['magnet'], 'mean')])


def _check_load_line(results_by_name):
    """Mean B_x / H_x of the magnet against the operating point H + N J(H) / mu0 = 0 of the reference law (bisection),
    B = mu0 H + J(H); the load-line slope B / (mu0 H) against -(1 - N) / N."""
    reference = _Reference()
    low, high = -2.0 * reference.coercivity, 0.0   # H + N J(H) / mu0 increases with H
    for _ in range(200):
        middle = 0.5 * (low + high)
        if middle + _LL_FACTOR * reference.polarization(middle) / MU0 > 0.0:
            high = middle
        else:
            low = middle
    field = 0.5 * (low + high)
    flux = reference.flux(field)
    derived = results_by_name['run'].summary()['derived']
    measured_B, measured_H = float(derived['B_magnet']), float(derived['H_magnet'])
    checks = SubChecks()
    checks.add_relative('operating_flux', measured_B, flux, _LL_TOLERANCE)
    checks.add_relative('operating_field', measured_H, field, _LL_TOLERANCE)
    checks.add_relative('load_line_slope', measured_B / (MU0 * measured_H), -(1.0 - _LL_FACTOR) / _LL_FACTOR,
                        _LL_TOLERANCE)
    return checks.result(knee_term=reference.knee_term(field))


# ---- magnetic_transient_magnet_demagnetization (2D) and _3d ----
_DM_PEAK = -4.5e5                 # A/m: the reverse pulse, past the knee (H_k ~ 5.01e5, width 5e4)
_DM_PULSE, _DM_STEPS = 1e-3, 10   # s: time of the peak, steps to it (then back to 0 at 2 x, held to 3 x)
_DM_EXPRESSION = f'max(0, 1 - abs(t - {_DM_PULSE!r}) / {_DM_PULSE!r})'
_DM_SIZE, _DM_ELEMENT = (4e-3, 4e-3), 1e-3
_DM_TOLERANCE = 1e-8              # 2D: uniform field (P1 exact), Newton to 1e-12, float32 parameters in the reference
_DM_BALANCE_TOLERANCE = 1e-6      # |energy_balance_error| / hysteresis_energy (the irreversible loss)
_DM_3D_TOLERANCE = 1e-5           # 3D: float32 probe samples
_DM_3D_SIZE, _DM_3D_CELL = (2e-3, 2e-3, 8e-3), 1e-3
_DM_LOSS_FLOOR = 0.1              # the pulse must cost more than 10 % of the remanence (else it tests nothing)


def _applied(time) -> float:
    return _DM_PEAK * max(0.0, 1.0 - abs(time - _DM_PULSE) / _DM_PULSE)


def _demag_spec_2d():
    """The magnet fills the window: H_x(t) on y_lo / y_hi, perfect magnetic conductor on the x faces (uniform H), no
    conductivity (each step static)."""
    geometry = [GeometrySpec('centre', 'point', {'x': 2.3e-3, 'y': 2.2e-3})]
    features = [FeatureSpec('drive', 'magnetic_field', ['y_lo', 'y_hi'],
                            {'H_x': _DM_PEAK, 'waveform': 'expression', 'waveform_expression': _DM_EXPRESSION}),
                FeatureSpec('sides', 'perfect_magnetic_conductor', ['x_lo', 'x_hi']),
                FeatureSpec('loop', 'bh_loop', ['centre'], {'axis': 'x'})]
    step = _DM_PULSE / _DM_STEPS
    return _spec_2d('Magnet demagnetisation: reverse pulse past the knee (2D)', _DM_SIZE, features, _DM_ELEMENT,
                    [MaterialSpec('ndfeb', properties=_properties(), selection=['all'])], geometry,
                    {'time_step': step, 'nonlinear_tolerance': 1e-12, 'nonlinear_max_iterations': 100},
                    3.0 * _DM_PULSE,
                    derived_values=[_scalar_2d('W_irreversible', 'hysteresis_energy'),
                                    _scalar_2d('balance_error', 'energy_balance_error')])


def _check_demag_2d(results_by_name):
    """Per step H against the pulse, B against the reference history (min of the knee term and the earlier cap); the
    final B (H = 0) against the recoil intercept J_a m; the loss positive and the energy balance closed."""
    reference = _Reference()
    results = results_by_name['run']
    loop = results.result(_PHYSICS, 'loop')
    fields, flux, times = ([float(value) for value in loop['x']], [float(value) for value in loop['series']['B_x']],
                           [float(value) for value in loop['time']])
    expected, cap = reference.history(fields)
    checks = SubChecks()
    checks.add_error('applied_field', max(abs(h - _applied(t)) for h, t in zip(fields, times)) / abs(_DM_PEAK),
                     _DM_TOLERANCE, steps=len(times))
    checks.add_error('flux_history', max(abs(b - e) for b, e in zip(flux, expected)) / reference.remanence,
                     _DM_TOLERANCE)
    final = reference.amplitude * cap
    checks.add_error('recoil_remanence', abs(flux[-1] - final) / reference.remanence, _DM_TOLERANCE,
                     measured=flux[-1], expected=final)
    checks.add('remanence_lost', final < (1.0 - _DM_LOSS_FLOOR) * reference.remanence, final)
    derived = results.summary()['derived']
    loss, balance = float(derived['W_irreversible']), float(derived['balance_error'])
    checks.add('irreversible_loss_positive', loss > 0.0, loss)
    checks.add_error('energy_balance', abs(balance) / max(abs(loss), 1e-300), _DM_BALANCE_TOLERANCE)
    return checks.result(cap=cap)


def _demag_spec_3d():
    """The selftests_transient3d slab layout on coarse cubes with a non-conducting magnet layer: H_x(t) uniform."""
    features = _slab_features('expression', 0.0, 'B_x')
    features[2].params.update({'H_x': _DM_PEAK, 'waveform_expression': _DM_EXPRESSION})
    centre = {'x': 0.5 * _DM_3D_SIZE[0], 'y': 0.5 * _DM_3D_SIZE[1], 'z': 0.5 * sum(_SLAB_RANGE)}
    geometry = [_box('slab', (0.0, 0.0, _SLAB_RANGE[0]), (_DM_3D_SIZE[0], _DM_3D_SIZE[1], _SLAB_RANGE[1])),
                GeometrySpec('centre_point', 'point', centre)]
    step = _DM_PULSE / _DM_STEPS
    return _spec_3d('Magnet demagnetisation: reverse pulse past the knee (3D)', _DM_3D_SIZE, features, _DM_3D_CELL,
                    [MaterialSpec('ndfeb', properties=_properties(), selection=['slab'])], geometry,
                    {'time_step': step, 'time_scheme': 'backward_euler', 'discretization': 'linear',
                     'nonlinear_tolerance': 1e-10}, 3.0 * _DM_PULSE,
                    derived_values=[_scalar_3d('W_irreversible', 'hysteresis_energy'),
                                    _scalar_3d('balance_error', 'energy_balance_error')])


def _check_demag_3d(results_by_name):
    """The centre B_x probe per step (t > 0) against the reference history of the applied pulse; the final value
    against the recoil intercept; loss positive, balance closed."""
    reference = _Reference()
    results = results_by_name['run']
    times, values = _series(results, 'centre_B')
    keep = times > 0.0
    times, values = times[keep], values[keep]
    expected, cap = reference.history([_applied(float(time)) for time in times])
    checks = SubChecks()
    checks.add_error('flux_history', max(abs(float(b) - e) for b, e in zip(values, expected)) / reference.remanence,
                     _DM_3D_TOLERANCE, steps=int(times.size))
    final = reference.amplitude * cap
    checks.add_error('recoil_remanence', abs(float(values[-1]) - final) / reference.remanence, _DM_3D_TOLERANCE)
    derived = results.summary()['derived']
    loss, balance = float(derived['W_irreversible']), float(derived['balance_error'])
    checks.add('irreversible_loss_positive', loss > 0.0, loss)
    checks.add_error('energy_balance', abs(balance) / max(abs(loss), 1e-300), _DM_BALANCE_TOLERANCE)
    return checks.result(cap=cap)


# ---- magnetic_transient_magnet_temperature ----
_TEMPERATURES = {'cold': 293.15, 'hot': 373.15}   # K, the parameter T_magnet of each run
_REMANENCE_EXPRESSION = '1.2 * (1 - 0.0012 * (T_magnet - 293.15))'     # B_r(T): -0.12 %/K
_COERCIVITY_EXPRESSION = '5e5 * (1 - 0.006 * (T_magnet - 293.15))'      # H_ci(T): -0.6 %/K
_TEMPERATURE_TOLERANCE = 1e-9     # H = 0 exactly (natural faces, no conductor): B = J(0) = B_r(T) of float32 values


def _temperature_spec(temperature):
    """The magnet fills the window, perfect magnetic conductor on every face (H = 0): one static step."""
    geometry = [GeometrySpec('centre', 'point', {'x': 2.3e-3, 'y': 2.2e-3})]
    features = [FeatureSpec('faces', 'perfect_magnetic_conductor', ['x_lo', 'x_hi', 'y_lo', 'y_hi']),
                FeatureSpec('loop', 'bh_loop', ['centre'], {'axis': 'x'})]
    spec = _spec_2d('Magnet remanence at a temperature (expression of a parameter)', _DM_SIZE, features, _DM_ELEMENT,
                    [MaterialSpec('ndfeb', properties=_properties(remanence=_REMANENCE_EXPRESSION,
                                                                  coercivity=_COERCIVITY_EXPRESSION),
                                  selection=['all'])], geometry,
                    {'time_step': 1e-3, 'nonlinear_tolerance': 1e-12}, 1e-3)
    spec.parameters = [ParameterSpec('T_magnet', temperature, 'magnet temperature [K]')]
    return spec


def _check_temperature(results_by_name):
    """B_x per run against B_r(T) = 1.2 (1 - 0.0012 (T - 293.15)) (float32), the field 0."""
    checks = SubChecks()
    for run, temperature in _TEMPERATURES.items():
        loop = results_by_name[run].result(_PHYSICS, 'loop')
        expected = float32_value(1.2 * (1.0 - 0.0012 * (temperature - 293.15)))
        checks.add_error(f'{run}_remanence', abs(float(loop['series']['B_x'][-1]) - expected) / expected,
                         _TEMPERATURE_TOLERANCE, measured=float(loop['series']['B_x'][-1]), expected=expected)
        checks.add_error(f'{run}_field', abs(float(loop['x'][-1])) / _MAGNET['coercivity'],
                         _TEMPERATURE_TOLERANCE)
    return checks.result()


# ---- magnetic_transient_3d_premagnetized_hysteresis ----
_PM_JA = {'ja_ms': 1.6e6, 'ja_a': 1100.0, 'ja_k': 400.0, 'ja_c': 0.2, 'ja_alpha': 1.6e-3}
# A/m initial M_x (B = mu0 M0 = 1.13 T at H = 0); from ~9.2e5 up alpha dM/dHe > 1 there: H(B) folds back, and any
# reverse field makes B jump
_PM_INITIAL = 9.0e5
# A/m amplitude, Hz, steps / period. The forward half wave first: the first step (927 A/m) is past the coercive field
# (~ja_k), so a reverse one would already switch the layer
_PM_FIELD, _PM_FREQUENCY, _PM_STEPS = 3e3, 50.0, 20
_PM_TOLERANCE = 1e-5              # float32 probe against the scalar model solved to 1e-13 T
_PM_START_TOLERANCE = 0.1         # first step against mu0 M0: reversible rise ~7 %, a demagnetised start ~19 % low


def _premagnetized_spec():
    features = _slab_features('sine', _PM_FREQUENCY, 'B_x')
    features[2].params['H_x'] = _PM_FIELD
    centre = {'x': 0.5 * _DM_3D_SIZE[0], 'y': 0.5 * _DM_3D_SIZE[1], 'z': 0.5 * sum(_SLAB_RANGE)}
    geometry = [_box('slab', (0.0, 0.0, _SLAB_RANGE[0]), (_DM_3D_SIZE[0], _DM_3D_SIZE[1], _SLAB_RANGE[1])),
                GeometrySpec('centre_point', 'point', centre)]
    step = 1.0 / (_PM_FREQUENCY * _PM_STEPS)
    return _spec_3d('Pre-magnetised Jiles-Atherton layer in a sine field (3D)', _DM_3D_SIZE, features, _DM_3D_CELL,
                    [MaterialSpec('steel', properties={**_PM_JA, 'ja_initial_m_x': _PM_INITIAL}, selection=['slab'])],
                    geometry, {'time_step': step, 'time_scheme': 'backward_euler', 'discretization': 'linear',
                               'nonlinear_tolerance': 1e-10, 'gauge_regularization': 1e-7}, step * _PM_STEPS)


def _premagnetized_reference(times):
    """B per step of the scalar JilesAtherton started from M = Mirr = M0, B = mu0 M0 (magnet_law.magnetize_ja), driven
    to H(t) by a bracketed Newton on B."""
    import numpy as np
    from .hysteresis import JilesAtherton
    from .magnet_law import magnetize_ja
    model = JilesAtherton(*([float32_value(value)] for value in _PM_JA.values()), label='reference Jiles-Atherton')
    magnetize_ja(model, np.array([[float32_value(_PM_INITIAL), 0.0]]))
    flux = []
    for time in times:
        target = _PM_FIELD * math.sin(2.0 * math.pi * _PM_FREQUENCY * time)
        bound = MU0 * (abs(target) + 2.0 * _PM_JA['ja_ms'])
        low, high, value = -bound, bound, float(model.state.B[0, 0])
        for _ in range(200):
            H, slope, trial = model.evaluate(np.array([[value, 0.0]]))
            residual = float(H[0, 0]) - target
            if residual > 0.0:
                high = value
            else:
                low = value
            guess = value - residual / max(float(slope[0, 0]), 1e-300)
            step = guess if low < guess < high else 0.5 * (low + high)
            if abs(step - value) <= 1e-13:
                value = step
                break
            value = step
        else:
            raise RuntimeError('the scalar Jiles-Atherton reference did not converge')
        model.accept(model.evaluate(np.array([[value, 0.0]]))[2])
        flux.append(value)
    return flux


def _check_premagnetized(results_by_name):
    """The centre B_x per step (t > 0) against the pre-magnetised scalar model; the first step near mu0 M0."""
    times, values = _series(results_by_name['run'], 'centre_B')
    keep = times > 0.0
    times, values = times[keep], values[keep]
    expected = _premagnetized_reference([float(time) for time in times])
    scale = max(abs(value) for value in expected)
    checks = SubChecks()
    checks.add_error('flux_history', max(abs(float(b) - e) for b, e in zip(values, expected)) / scale, _PM_TOLERANCE,
                     steps=int(times.size))
    remanent = MU0 * float32_value(_PM_INITIAL)
    checks.add_relative('starts_magnetized', float(values[0]), remanent, _PM_START_TOLERANCE)
    return checks.result(initial_flux=remanent)


# ---- magnetic_transient_superconductor_bean ----
_SC_HALF, _SC_ELEMENT = 1e-3, 20e-6                     # m: half thickness a (along y), triangles
_SC_WIDTH = 2 * _SC_ELEMENT                              # m, x (perfect magnetic conductor faces: 1D, two columns)
_SC_CRITICAL, _SC_INDEX = 1e8, 30.0                      # J_c [A/m^2], n
_SC_PENETRATION = _SC_CRITICAL * _SC_HALF                # H_p = J_c a [A/m]
_SC_AMPLITUDE = 0.5 * _SC_PENETRATION                    # H_m [A/m]
_SC_FREQUENCY, _SC_STEPS, _SC_PERIODS = 1.0, 200, 2      # Hz, steps per period, periods (the second is measured)
_SC_THICKNESS = 1.0                                      # m
_SC_CRITICAL_FIELD = 1e-4                                # V/m, E_c
# Reference: the same power law solved in 1D for H. Bean's (2 / 3) mu0 H_m^3 / H_p is only reported: at n 30 the stored
# current creeps below J_c while E << E_c, so the flux goes deeper and the loss (~1 / J^2) is well above Bean's
_SC_REFERENCE_CELLS, _SC_REFERENCE_SAMPLES = 200, 4000   # cells over the half thickness, loss samples over a period
_SC_TOLERANCE = 0.05             # 20 um triangles and backward-Euler steps against the fine 1D solution
_SC_BALANCE_TOLERANCE = 1e-6     # |energy_balance_error| / eddy_energy


def _bean_spec():
    """A slab 2a thick along y filling the window, H_x = H_m sin(2 pi f t) applied on both y faces, perfect magnetic
    conductor on the x faces (a 1D problem), the superconductor feature over it."""
    features = [FeatureSpec('drive', 'magnetic_field', ['y_lo', 'y_hi'],
                            {'H_x': _SC_AMPLITUDE, 'waveform': 'sine', 'frequency': _SC_FREQUENCY}),
                FeatureSpec('sides', 'perfect_magnetic_conductor', ['x_lo', 'x_hi']),
                FeatureSpec('tape', 'superconductor', ['all'], {'critical_current_density': _SC_CRITICAL,
                                                                'power_index': _SC_INDEX,
                                                                'critical_field': _SC_CRITICAL_FIELD})]
    step = 1.0 / (_SC_FREQUENCY * _SC_STEPS)
    return _spec_2d('Superconducting slab in an AC field (E-J power law)', (_SC_WIDTH, 2.0 * _SC_HALF), features,
                    _SC_ELEMENT, [], [], {'time_step': step, 'thickness': _SC_THICKNESS, 'nonlinear_tolerance': 1e-8,
                                          'nonlinear_max_iterations': 100},
                    _SC_PERIODS * step * _SC_STEPS,
                    derived_values=[_scalar_2d('Q_cycle', 'tape_cycle_loss'), _scalar_2d('E_eddy', 'eddy_energy'),
                                    _scalar_2d('balance_error', 'energy_balance_error')])


def _power_law_slab_loss():
    """Loss of the last period per volume [J/m^3] of the slab by an independent 1D solution in H: mu0 dH/dt = dE/dx,
    J = dH/dx, E = E_c (J / J_c)^n on the half thickness (H(0) the drive, E = 0 at the centre), adaptive LSODA."""
    import numpy as np
    from scipy.integrate import solve_ivp
    width = _SC_HALF / _SC_REFERENCE_CELLS
    omega = 2.0 * math.pi * _SC_FREQUENCY

    def current_and_field(time, inner):   # J, E at the cell centres; inner: H / H_m at the cell edges past the surface
        levels = np.concatenate(([math.sin(omega * time)], inner))
        ratio = np.diff(levels) * (_SC_AMPLITUDE / (width * _SC_CRITICAL))
        return _SC_CRITICAL * ratio, _SC_CRITICAL_FIELD * np.sign(ratio) * np.abs(ratio) ** _SC_INDEX

    def rate(time, inner):
        electric = current_and_field(time, inner)[1]
        return np.diff(np.append(electric, -electric[-1])) / (MU0 * width * _SC_AMPLITUDE)   # E odd about the centre

    period = 1.0 / _SC_FREQUENCY
    end = _SC_PERIODS * period
    times = np.linspace(end - period, end, _SC_REFERENCE_SAMPLES + 1)
    solution = solve_ivp(rate, (0.0, end), np.zeros(_SC_REFERENCE_CELLS), method='LSODA', t_eval=times, lband=1,
                         uband=1, rtol=1e-7, atol=1e-9, max_step=period / _SC_STEPS)
    if not solution.success:
        raise RuntimeError(f'the 1D power-law slab reference failed: {solution.message}')
    power = np.empty(times.size)
    for index, time in enumerate(times):
        current, electric = current_and_field(time, solution.y[:, index])
        power[index] = float(current @ electric) / _SC_REFERENCE_CELLS   # mean J E over the half thickness
    return float(np.sum(0.5 * (power[1:] + power[:-1]) * np.diff(times)))


def _check_bean(results_by_name):
    """The last period's tape_cycle_loss / volume against the 1D power-law solution (Bean's value reported); the
    energy balance."""
    derived = results_by_name['run'].summary()['derived']
    volume = _SC_WIDTH * 2.0 * _SC_HALF * _SC_THICKNESS
    bean = 2.0 / 3.0 * MU0 * _SC_AMPLITUDE ** 3 / _SC_PENETRATION
    checks = SubChecks()
    checks.add_relative('cycle_loss', float(derived['Q_cycle']) / volume, _power_law_slab_loss(), _SC_TOLERANCE)
    checks.add_error('energy_balance', abs(float(derived['balance_error'])) / abs(float(derived['E_eddy'])),
                     _SC_BALANCE_TOLERANCE)
    return checks.result(bean_loss_J_m3=bean)


_MAGNET_TEXT = (f"B_r {_MAGNET['remanence']:g} T, mu_dc {_MAGNET['mu_dc']:g}, magnet_coercivity "
                f"{_MAGNET['coercivity']:g} A/m, magnet_knee_width {_MAGNET['width']:g} A/m")

MAGNETOSTATICS_MAGNET_CASES = (
    SelfTestCase(
        name='magnet_law_curve',
        label='Nonlinear magnet law: knee, inversion, tangent, recoil line',
        description=('magnet_law.MagnetLaw without a model run, against an independent scalar construction (J_a, H_k '
                     f'by bisection; {_MAGNET_TEXT}): J(0) = B_r, J(-H_ci) = 0 and J_a / H_k ({_LAW_TOLERANCE:g}), the '
                     f'inversion H(B(H)) over -1.5 .. 0.5 H_ci ({_LAW_INVERSION_TOLERANCE:g} H_ci), the 3 x 3 tangent '
                     'and dw/dB = H of an oblique 3-component magnet with a saturating reversible part (virgin and '
                     f'lowered caps) against central differences ({_LAW_FD_TOLERANCE:g}), the recoil intercept J_a '
                     'tanh((H1 + H_k) / H_w) after a commit at H1 = -0.9 H_ci, and a parameter change keeping the '
                     'cap.'),
        specs=lambda: {}, check=_check_law),
    SelfTestCase(
        name='magnetostatics_magnet_load_line',
        label='Magnetostatics: nonlinear magnet cylinder on its load line',
        description=(f'magnetostatics, P2 triangles ({_LL_FINE * 1e3:g} mm in the magnet, {_LL_COARSE * 1e3:g} mm '
                     f'outside): a cylinder of radius {_LL_RADIUS * 1e3:g} mm magnetised along x ({_MAGNET_TEXT}) at '
                     f'the centre of an insulated {2 * _LL_HALF * 1e3:g} mm square. A uniformly magnetised circular '
                     'cylinder has a uniform H = -N J / mu0, N = (1 + (R / L)^2) / 2 inside a flux-excluding circle '
                     'of radius L (the square taken as its inscribed circle), also for the nonlinear law; the knee '
                     'sets the operating point H + N J(H) / mu0 = 0 (knee term ~0.9). Mean B_x and H_x of the magnet '
                     f'and their ratio against the reference, tolerance {_LL_TOLERANCE:g}.'),
        specs=lambda: {'run': _load_line_spec()}, check=_check_load_line),
)

TRANSIENT_MAGNET_CASES = (
    SelfTestCase(
        name='magnetic_transient_magnet_demagnetization',
        label='Magnetic fields transient: irreversible demagnetisation of a magnet by a reverse pulse',
        description=(f'magnetic_fields_transient: the magnet ({_MAGNET_TEXT}, along x) fills a '
                     f'{_DM_SIZE[0] * 1e3:g} mm square of {_DM_ELEMENT * 1e3:g} mm triangles, H_x = {_DM_PEAK:g} A/m '
                     f'x {_DM_EXPRESSION} on y_lo / y_hi (perfect magnetic conductor x faces: H uniform, no '
                     f'conductor), {3 * _DM_STEPS} steps. Per step H against the pulse and B against the recoil-line '
                     'construction (B = mu0 H + J_a min(tanh((H + H_k) / H_w), m) + mu0 (mu_dc - 1) H, m the lowest '
                     f'knee term before), the final remanence J_a m (tolerance {_DM_TOLERANCE:g}: uniform field, '
                     'Newton to 1e-12); hysteresis_energy (the irreversible loss) > 0 and |energy_balance_error| / it '
                     f'<= {_DM_BALANCE_TOLERANCE:g}.'),
        specs=lambda: {'run': _demag_spec_2d()}, check=_check_demag_2d),
    SelfTestCase(
        name='magnetic_transient_magnet_temperature',
        label='Magnetic fields transient: magnet remanence at two temperatures',
        description=('magnetic_fields_transient: the magnet fills a 4 mm square with perfect magnetic conductor on '
                     f'every face (H = 0), remanence_x = {_REMANENCE_EXPRESSION} and magnet_coercivity = '
                     f'{_COERCIVITY_EXPRESSION} of the parameter T_magnet, runs at {_TEMPERATURES} K, one step: B_x '
                     f'= B_r(T) (float32) and H_x = 0, tolerance {_TEMPERATURE_TOLERANCE:g}.'),
        specs=lambda: {run: _temperature_spec(value) for run, value in _TEMPERATURES.items()},
        check=_check_temperature),
    SelfTestCase(
        name='magnetic_transient_superconductor_bean',
        label='Magnetic fields transient: AC loss of a superconducting slab (E-J power law)',
        description=(f'magnetic_fields_transient: a slab {2 * _SC_HALF * 1e3:g} mm thick (y) and '
                     f'{_SC_WIDTH * 1e3:g} mm wide on {_SC_ELEMENT * 1e6:g} um triangles, superconductor feature '
                     f'(J_c {_SC_CRITICAL:g} A/m^2, n {_SC_INDEX:g}, E_c 1e-4 V/m), H_x = {_SC_AMPLITUDE:g} sin(2 pi '
                     f'{_SC_FREQUENCY:g} t) A/m (half the penetration field J_c a) on both faces, perfect magnetic '
                     f'conductor on the x faces, {_SC_PERIODS} periods of {_SC_STEPS} backward-Euler steps. The second '
                     "period's tape_cycle_loss per volume against an independent 1D solution of the same power law in H "
                     f'({_SC_REFERENCE_CELLS} cells, adaptive steps; tolerance {_SC_TOLERANCE:g}: the triangles and the '
                     'steps), |energy_balance_error| / eddy_energy <= '
                     f"{_SC_BALANCE_TOLERANCE:g}. Bean's (2 / 3) mu0 H_m^3 / H_p is reported, not compared: flux creep "
                     'at this n raises the loss above it.'),
        specs=lambda: {'run': _bean_spec()}, check=_check_bean, heavy=True),
)

TRANSIENT_3D_MAGNET_CASES = (
    SelfTestCase(
        name='magnetic_transient_3d_magnet_demagnetization',
        label='Magnetic fields transient 3D: irreversible demagnetisation of a magnet layer',
        description=('The magnetic_transient_3d hysteresis layout on 1 mm Kuhn cubes (linear edge elements, backward '
                     f'Euler) with a non-conducting magnet layer ({_MAGNET_TEXT}, along x) in H_x = {_DM_PEAK:g} A/m '
                     f'x {_DM_EXPRESSION} on z_lo / z_hi (uniform H): the centre B_x per step against the recoil-line '
                     f'construction and the final remanence J_a m (tolerance {_DM_3D_TOLERANCE:g}, float32 probe); '
                     'hysteresis_energy > 0 and |energy_balance_error| / it <= '
                     f'{_DM_BALANCE_TOLERANCE:g}.'),
        specs=lambda: {'run': _demag_spec_3d()}, check=_check_demag_3d),
    SelfTestCase(
        name='magnetic_transient_3d_premagnetized_hysteresis',
        label='Magnetic fields transient 3D: pre-magnetised Jiles-Atherton layer',
        description=('The magnetic_transient_3d hysteresis layout on 1 mm Kuhn cubes with a non-conducting '
                     f'Jiles-Atherton layer ({_PM_JA}) started from ja_initial_m_x = {_PM_INITIAL:g} A/m (B = mu0 M0 '
                     f'at H = 0) in H_x = {_PM_FIELD:g} sin(2 pi {_PM_FREQUENCY:g} t) A/m, one period of {_PM_STEPS} '
                     'steps: the centre B_x per step against the scalar inverse JA model started from the same '
                     f'state (tolerance {_PM_TOLERANCE:g}), the first step near the remanent mu0 M0 (tolerance '
                     f'{_PM_START_TOLERANCE:g}).'),
        specs=lambda: {'run': _premagnetized_spec()}, check=_check_premagnetized),
)
