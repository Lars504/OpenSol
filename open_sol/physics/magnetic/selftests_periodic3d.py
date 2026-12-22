"""Self-tests of the periodic_steady_state study of magnetic_fields_transient_3d (harmonic balance, periodic_fem3d.py):
a linear conducting core in a resistive coil, driven by a current and by a voltage, against the impedance and the loss
of magnetic_fields_ac_3d on the same mesh; a saturating layer in a uniform sine field, whose H and B(H) are known at
every time, and the same layer conducting (energy balance); Jiles-Atherton layers and a nonlinear magnet in a uniform
field against their scalar laws; a solid conductor with terminals on mirror planes, both
drives with a dc part, against magnetic_fields_ac_3d and its dc resistance; that conductor and a half coil in external
circuits, linear and switched, against the conductor's own impedances and the loop voltages; a scripted antiperiodic
sector (saturating, quadratic elements, a current-driven bar) against its full box; a conducting block in a field at
infinity and the coil beside both open boundaries against magnetic_fields_ac_3d; core loss of a uniform field with a
third harmonic and of a rotating one against its integrals. Specs built fresh; registered by definition_transient3d."""
import cmath
import math

import numpy as np

from ...core.constants import MU0
from ...model.schema import PERIODIC_STEADY_STATE_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, last_value
from ...model.spec import DerivedValueSpec, FeatureSpec, GeometrySpec, MaterialSpec, StudySpec
from .selftests_ac_fem3d import (_POWER_VALUE, BUS_CURRENT, BUS_FREQUENCY, BUS_SIGMA, BUS_SIZE, BUS_VOLTAGE,
                                 COARSE_COIL_CELL, MAGNETIC_AC_3D_TYPE_NAME, _ac_spec, _coil_spec, bus_spec,
                                 complex_result, result_impedance)
from .selftests_3d import _box
from .selftests_core_loss import _COEFFICIENTS, _TR3_CORES, _TR3_FEATURES, _TR3_FREQUENCY, _transient_3d_spec
from .selftests_periodic import _phasors
from .selftests_transient3d import (_QUIET_GAUGE, _SAT_FIELD, _SAT_FREQUENCY, _SAT_PERMEABILITY, _SAT_POLARIZATION,
                                    _SLAB_RANGE, TRANSIENT_3D_TYPE_NAME, _derived, _saturation_flux, _saturation_spec,
                                    _scalar_value, _slab_features, _spec)
from .selftests_transient3d_hysteresis import _JA, _JA_CELL, _JA_FREQUENCY, _JA_GAUGE, _JA_SIZE

_MAGNETIC = 'magnetic'
_NEWTON = 1e-10
_LOSS_VALUE, _ENERGY_VALUE, _INPUT_VALUE, _EDDY_VALUE = 'P_eddy', 'W_mean', 'W_input', 'W_eddy'


def _study(highest_order):
    return StudySpec(type=PERIODIC_STEADY_STATE_STUDY, settings={
        'period': 0.0, 'highest_order': highest_order, 'harmonics': 'auto', 'n_samples': 2, 'newton_tolerance': _NEWTON,
        'newton_max_iterations': 60})


# ---- magnetic_periodic_3d_linear_ac ----
_FREQUENCY = 1e5               # Hz: skin depth 30 um in the 80 um thick core
_SIGMA = 5.8e7                 # S/m, core and winding
_CURRENT, _VOLTAGE = 0.2, 1.0  # A, V
_OFFSET = 0.5                  # of the voltage drive, x its amplitude: a dc current V0 / R (orders 0 and 1)
# one system per order, both by a host factor; the gauge terms differ (by 1 / mu_e) at _QUIET_GAUGE x O(mu_r)
_AC_TOLERANCE = 1e-5
_DC_TOLERANCE = 1e-9           # I_0 = offset V / R: the coil row alone


def _linear_spec(drive):
    """The magnetic_ac_3d_coil_inductance coil (linear elements, coarse cubes) with a conducting core and a resistive
    winding: magnetic_fields_ac_3d ('ac') or the periodic study with the coil driven by a sine 'current' / an offset
    sine 'voltage'."""
    ac = drive == 'ac'
    spec = _coil_spec('linear', type_name=MAGNETIC_AC_3D_TYPE_NAME if ac else TRANSIENT_3D_TYPE_NAME)
    spec.title = f'3D periodic steady state: coil with a conducting core ({drive})'
    physics = spec.physics[0]
    physics.settings['gauge_regularization'] = _QUIET_GAUGE
    spec.materials[0].properties['sigma_dc'] = _SIGMA
    spec.materials.append(MaterialSpec('copper', properties={'sigma_dc': _SIGMA}, selection=['winding']))
    if ac:
        physics.settings['frequency'] = _FREQUENCY
    else:
        physics.features[0].params.update({
            'drive': drive, 'current': _CURRENT, 'voltage': _VOLTAGE, 'waveform': 'sine', 'frequency': _FREQUENCY,
            'offset': _OFFSET if drive == 'voltage' else 0.0})
        physics.features.append(FeatureSpec('harmonics', 'harmonic_analysis', [],
                                            {'period': 0.0, 'n_harmonics': 1, 'field': 'B_x'}))
        spec.study = _study(1)
    spec.derived_values = [_scalar_value(_LOSS_VALUE, 'eddy_loss')]
    return spec


def _check_linear(results_by_name):
    """V_1 / I_1 of both drives against the AC impedance, the eddy loss per |I_1|^2 against the AC one, the drives held,
    the dc current V_0 / R."""
    checks = SubChecks()
    reference = results_by_name['ac'].result(_MAGNETIC, 'coil')
    impedance = result_impedance(reference)
    loss = _derived(results_by_name['ac'], _LOSS_VALUE) / abs(complex_result(reference, 'current')) ** 2
    for drive, amplitude in (('current', _CURRENT), ('voltage', _VOLTAGE)):
        results = results_by_name[drive]
        phasors = {name: _phasors(results, f'coil_{name}') for name in ('current', 'voltage')}
        measured = phasors['voltage'][1] / phasors['current'][1]
        checks.add_error(f'{drive}_impedance', abs(measured - impedance) / abs(impedance), _AC_TOLERANCE,
                         measured=[measured.real, measured.imag], expected=[impedance.real, impedance.imag])
        checks.add_error(f'{drive}_drive', abs(phasors[drive][1] + 1j * amplitude) / amplitude, _AC_TOLERANCE)
        checks.add_relative(f'{drive}_eddy_loss', _derived(results, _LOSS_VALUE) / abs(phasors['current'][1]) ** 2,
                            loss, _AC_TOLERANCE)
    resistance = float(results_by_name['voltage'].result(_MAGNETIC, 'coil')['resistance'])
    checks.add_relative('voltage_dc_current', _phasors(results_by_name['voltage'], 'coil_current')[0],
                        _OFFSET * _VOLTAGE / resistance, _DC_TOLERANCE)
    return checks.result(resistance=resistance)


# ---- magnetic_periodic_3d_saturating ----
_HIGHEST = 15
_LAW_TOLERANCE = 1e-9          # (H, B) of one element on the closed curve: its closed-form inverse
_FIELD_TOLERANCE = 1e-6        # the uniform field is exact in the edge space (Newton to 1e-10 of all force terms)
_IRON_SIGMA = 2e6              # S/m of the conducting twin (skin depth 1.6 mm unsaturated, layer 4 mm)
_BALANCE_TOLERANCE = 1e-2      # its |input - eddy| / eddy energy: aliasing of the stored energy's rate


def _saturating_spec(conducting):
    """magnetic_transient_3d_saturation's iron layer (J_s curve) under the periodic study, with a B-H loop."""
    spec = _saturation_spec('polarization')
    spec.title = f"3D periodic steady state: {'conducting ' if conducting else ''}iron layer in a uniform sine field"
    if conducting:
        spec.materials[0].properties['sigma_dc'] = _IRON_SIGMA
    spec.physics[0].features += [
        FeatureSpec('loop', 'bh_loop', ['centre_point'], {'axis': 'x'}),
        FeatureSpec('harmonics', 'harmonic_analysis', [], {'period': 0.0, 'n_harmonics': _HIGHEST, 'field': 'H_x'})]
    spec.study = _study(_HIGHEST)
    spec.derived_values = [_scalar_value(_ENERGY_VALUE, 'energy'), _scalar_value(_INPUT_VALUE, 'input_energy'),
                           _scalar_value(_EDDY_VALUE, 'eddy_energy')]
    return spec


def _check_saturating(results_by_name):
    """Insulating iron: every sample of the period on B(H); the harmonics of H up to the highest order those of H0 sin
    (H_x is continuous: the applied field everywhere); the probe's harmonics those of the B samples; no work over the
    period. Conducting iron: the energy balance."""
    checks = SubChecks()
    results = results_by_name['insulating']
    loop = results.result(_MAGNETIC, 'loop')
    field, flux = (np.asarray(values, dtype=np.float64)[:-1] for values in (loop['x'], loop['series']['B_x']))
    expected = np.sign(field) * _saturation_flux(np.abs(field))
    peak = float(np.abs(flux).max())
    checks.add_error('law', float(np.abs(flux - expected).max()) / peak, _LAW_TOLERANCE, samples=int(field.size))
    field_harmonics, flux_harmonics = (2.0 * np.fft.rfft(values)[:_HIGHEST + 1] / field.size
                                       for values in (field, flux))
    drive = np.zeros(_HIGHEST + 1, dtype=np.complex128)
    drive[1] = -1j * _SAT_FIELD
    checks.add_error('uniform_field', float(np.abs(field_harmonics - drive).max()) / _SAT_FIELD, _FIELD_TOLERANCE)
    probe = np.asarray(_phasors(results, 'centre_B')[1:])
    checks.add_error('probe_harmonics', float(np.abs(probe - flux_harmonics[1:]).max()) / peak, _FIELD_TOLERANCE)
    checks.add_bound('third_harmonic', abs(probe[2]) / abs(probe[0]), 1e-2, at_least=True)   # it saturates
    checks.add_error('no_work', abs(_derived(results, _INPUT_VALUE)) / _derived(results, _ENERGY_VALUE),
                     _FIELD_TOLERANCE)
    conducting = results_by_name['conducting']
    eddy = _derived(conducting, _EDDY_VALUE)
    checks.add_error('conducting_balance', abs(_derived(conducting, _INPUT_VALUE) - eddy) / eddy, _BALANCE_TOLERANCE)
    return checks.result(peak=peak)


# ---- magnetic_periodic_3d_hysteresis ----
# Non-conducting layers in H_x = offset + amplitude sin(2 pi f t): H_x is the applied field in every layer (tangential
# continuity), so each layer's B follows from its scalar law driven by H. 'symmetric': a Jiles-Atherton layer alone
# (rule points, odd orders only); 'biased': its accommodated minor loop (one law point per element) beside a nonlinear
# magnet against the field, driven past its knee
_LOOP_CASES = {'symmetric': ('quadratic', 0.0, 1000.0), 'biased': ('linear', 500.0, 400.0)}   # order, offset, A/m
_LOOP_ORDERS = 5               # orders of B compared
_LOOP_SPLIT = 4e-3             # m: the magnet above this height of the biased case's slab
_LOOP_MAGNET = {'remanence': 0.5, 'mu_dc': 1.05, 'coercivity': 1200.0, 'width': 500.0}   # T, 1, A/m, A/m
_REFERENCE_STEPS, _REFERENCE_CYCLES = 2000, 12   # midpoint increments of H per period, periods from the virgin state
_REFERENCE_CLOSURE = 1e-4      # the last cycle's change of B / amplitude of B
_LOOP_TOLERANCE = 5e-3         # truncation of B at _HIGHEST (kinks at the turning points), polygon area (0.2 %)
# H against the drive and the magnet's B: the gauge currents beside a layer (~4e-3 A/m per tesla in the time steps'
# case at the same _JA_GAUGE, 4e-6 of H here) with a margin of 10; float32 tables
_DRIVE_TOLERANCE = 5e-5
_LOOP_BALANCE = 1e-6           # |energy_balance_error| / hysteresis_energy: the Newton residual
_DENSITY_TOLERANCE = 1e-5      # the w_hyst field's integral against hysteresis_energy (float32 field)
_HYSTERESIS_VALUE, _BALANCE_VALUE, _DENSITY_VALUE = 'W_hysteresis', 'balance_error', 'W_density'


def _loop_spec(case, initial=0.0, **settings):
    order, offset, amplitude = _LOOP_CASES[case]
    magnet = case == 'biased'
    features = _slab_features('sine', _JA_FREQUENCY, 'B_x')
    features[2].params.update({'H_x': amplitude, 'offset': offset / amplitude})
    features += [FeatureSpec('loop', 'bh_loop', ['centre_point'], {'axis': 'x'}),
                 FeatureSpec('harmonics', 'harmonic_analysis', [],
                             {'period': 0.0, 'n_harmonics': _LOOP_ORDERS, 'field': 'B_x'})]
    top = _LOOP_SPLIT if magnet else _SLAB_RANGE[1]
    geometry = [_box('slab', (0.0, 0.0, _SLAB_RANGE[0]), (_JA_SIZE[0], _JA_SIZE[1], top)),
                GeometrySpec('centre_point', 'point', {'x': 0.93e-3, 'y': 1.1e-3, 'z': 3.3e-3})]
    properties = dict(_JA)
    if initial:
        properties['ja_initial_m_x'] = initial
    materials = [MaterialSpec('steel', properties=properties, selection=['slab'])]
    if magnet:
        features.append(FeatureSpec('magnet_B', 'probe', ['magnet_point'], {'component': 'B_x'}))
        geometry += [_box('magnet', (0.0, 0.0, top), (_JA_SIZE[0], _JA_SIZE[1], _SLAB_RANGE[1])),
                     GeometrySpec('magnet_point', 'point', {'x': 0.93e-3, 'y': 1.1e-3, 'z': 5.3e-3})]
        materials.append(MaterialSpec('ferrite', selection=['magnet'], properties={
            'mu_dc': _LOOP_MAGNET['mu_dc'], 'remanence_x': -_LOOP_MAGNET['remanence'],
            'magnet_coercivity': _LOOP_MAGNET['coercivity'], 'magnet_knee_width': _LOOP_MAGNET['width']}))
    spec = _spec(f'3D periodic steady state: Jiles-Atherton layer in a uniform field ({case} loop)', _JA_SIZE, features,
                 _JA_CELL, materials, geometry,
                 {'discretization': order, 'gauge_regularization': _JA_GAUGE, **settings}, 1.0 / _JA_FREQUENCY,
                 derived_values=[_scalar_value(_HYSTERESIS_VALUE, 'hysteresis_energy'),
                                 _scalar_value(_BALANCE_VALUE, 'energy_balance_error'),
                                 DerivedValueSpec(_DENSITY_VALUE, f'{_MAGNETIC}_w_hyst', ['slab'], 'integral')])
    spec.study = _study(_HIGHEST)
    return spec


def _loop_reference(offset, amplitude) -> tuple:
    """(B [T] at the _REFERENCE_STEPS instants of the last period, its loop area [J/m^3], the change of B over that
    period): the scalar law dMirr / dHe = max(+-(Man - Mirr), 0) / k, M = (1 - c) Mirr + c Man, He = H + alpha M, by
    explicit midpoint increments of H from the virgin state (no code of the solver)."""
    ms, a, k, c, alpha = _JA.values()

    def slopes(effective, irreversible, sign):
        """d(He, Mirr) / dH and Man."""
        x = effective / a
        if abs(x) < 1e-3:
            value, slope = x / 3.0, 1.0 / 3.0
        else:
            value, slope = 1.0 / math.tanh(x) - 1.0 / x, 1.0 / x ** 2 - 1.0 / math.sinh(x) ** 2
        pinned = max((ms * value - irreversible) * sign, 0.0) / k
        gain = 1.0 / (1.0 - alpha * ((1.0 - c) * pinned + c * ms * slope / a))
        return gain, pinned * gain, ms * value

    def flux(field, effective):   # He = H + alpha M
        return MU0 * (field + (effective - field) / alpha)

    steps = range(_REFERENCE_STEPS + 1)
    period = [offset + amplitude * math.sin(2.0 * math.pi * n / _REFERENCE_STEPS) for n in steps]
    effective = irreversible = 0.0
    for cycle in range(-1, _REFERENCE_CYCLES):
        drive = [offset * n / _REFERENCE_STEPS for n in steps] if cycle < 0 else period   # to the mean, the periods
        fluxes, area = [flux(drive[0], effective)], 0.0
        for low, high in zip(drive, drive[1:]):
            step, sign = high - low, 1.0 if high >= low else -1.0
            rates = slopes(effective, irreversible, sign)
            rates = slopes(effective + 0.5 * step * rates[0], irreversible + 0.5 * step * rates[1], sign)
            effective, irreversible = effective + step * rates[0], irreversible + step * rates[1]
            fluxes.append(flux(high, effective))
            area += 0.5 * (low + high) * (fluxes[-1] - fluxes[-2])
    return np.asarray(fluxes[:-1]), area, abs(fluxes[-1] - fluxes[0])


def _series_phasors(values, highest) -> np.ndarray:
    """Cosine-convention phasors of orders 0..highest of one period's equidistant samples."""
    out = 2.0 * np.fft.rfft(values)[:highest + 1] / values.size
    out[0] *= 0.5
    return out


def _magnet_flux(offset, amplitude) -> tuple:
    """(B_0, B_1) of the magnet (easy axis -x): the recoil line through its lowest field -(offset + amplitude). J_a and
    H_k in closed form of J_a tanh(H_k / H_w) = B_r, J_a tanh((H_k - H_ci) / H_w) = mu0 (mu_dc - 1) H_ci."""
    remanence, permeability, coercivity, width = _LOOP_MAGNET.values()
    ratio = MU0 * (permeability - 1.0) * coercivity / remanence
    span = math.tanh(coercivity / width)   # t = tanh((H_k - H_ci) / H_w): span t^2 + (1 - ratio) t - ratio span = 0
    root = 2.0 * ratio * span / (1.0 - ratio + math.sqrt((1.0 - ratio) ** 2 + 4.0 * ratio * span ** 2))
    knee = coercivity + width * math.atanh(root)
    kept = remanence / math.tanh(knee / width) * math.tanh((knee - offset - amplitude) / width)
    return MU0 * permeability * offset - kept, -1j * MU0 * permeability * amplitude


def _check_loops(results_by_name):
    """Per case: the harmonics of H in the layer those of the drive, those of B and the loop area against the scalar
    law, hysteresis_energy = area x volume = the integral of w_hyst, the energy balance; biased: the magnet's B on its
    recoil line. What validation refuses."""
    from ...model.schema import get_registry
    from ...model.validate import validate
    checks = SubChecks()
    for case, (_, offset, amplitude) in _LOOP_CASES.items():
        results = results_by_name[case]
        reference, area, change = _loop_reference(offset, amplitude)
        checks.add_error(f'{case}_reference_closes', change / (0.5 * float(np.ptp(reference))), _REFERENCE_CLOSURE)
        loop = results.result(_MAGNETIC, 'loop')
        drive = np.zeros(_HIGHEST + 1, dtype=np.complex128)
        drive[:2] = offset, -1j * amplitude
        applied = _series_phasors(np.asarray(loop['x'], dtype=np.float64)[:-1], _HIGHEST)
        checks.add_error(f'{case}_uniform_field', float(np.abs(applied - drive).max()) / amplitude, _DRIVE_TOLERANCE)
        measured, expected = _phasors(results, 'centre_B'), _series_phasors(reference, _LOOP_ORDERS)
        for order in range(_LOOP_ORDERS + 1):
            error = (abs(measured[order] - expected[order]) if order
                     else abs(abs(measured[0]) - abs(expected[0])))   # the table's order 0 is |mean|
            checks.add_error(f'{case}_B_order_{order}', error / abs(expected[1]), _LOOP_TOLERANCE,
                             measured=abs(measured[order]), expected=abs(expected[order]))
        checks.add_relative(f'{case}_loop_area', float(loop['loop_energy_density']), area, _LOOP_TOLERANCE)
        height = (_LOOP_SPLIT if case == 'biased' else _SLAB_RANGE[1]) - _SLAB_RANGE[0]
        energy = _derived(results, _HYSTERESIS_VALUE)
        checks.add_relative(f'{case}_hysteresis_energy', energy, area * _JA_SIZE[0] * _JA_SIZE[1] * height,
                            _LOOP_TOLERANCE)
        checks.add_relative(f'{case}_loss_density', _derived(results, _DENSITY_VALUE), energy, _DENSITY_TOLERANCE)
        checks.add_error(f'{case}_energy_balance', abs(_derived(results, _BALANCE_VALUE)) / abs(energy), _LOOP_BALANCE)
    measured = _phasors(results_by_name['biased'], 'magnet_B')
    mean, fundamental = _magnet_flux(*_LOOP_CASES['biased'][1:])
    for name, error in (('mean', abs(measured[0]) - abs(mean)), ('fundamental', measured[1] - fundamental),
                        ('order_2', measured[2])):
        checks.add_error(f'magnet_{name}', abs(error) / _LOOP_MAGNET['remanence'], _DRIVE_TOLERANCE)
    registry = get_registry()
    for name, spec, text in (
            ('vector_model', _loop_spec('biased', hysteresis_model='vector'), "hysteresis_model 'vector'"),
            ('initial_magnetisation', _loop_spec('biased', initial=1e5), 'forgotten its start state')):
        errors = [issue.message for issue in validate(spec, registry) if issue.level == 'error']
        checks.add(f'{name}_refused', any(text in message for message in errors), errors=errors)
    return checks.result(magnet_mean=mean)


# ---- magnetic_periodic_3d_solid_conductor ----
# the quarter busbar: half width (symmetry y_lo: current_factor 2) and half length (terminal x_hi on an antisymmetry
# plane: voltage_factor 2), 2 x 1 x 16 cubes; the z sides are insulation, the return path of the current
_BUS_QUARTER = (0.5 * BUS_SIZE[0], 0.5 * BUS_SIZE[1], BUS_SIZE[2])
_BUS_FACES = {'symmetry': ['y_lo'], 'perfect_magnetic_conductor': ['y_hi'], 'antisymmetry': ['x_hi']}
_BUS_PHASE = 30.0              # deg: the shown sample t = T holds a part of the sine
_BUS_OFFSET = 3.0              # x the amplitude: orders 0 and 1, J never reverses (|J| has no further orders)
_BUS_POINT = tuple(share * length for share, length in zip((0.3, 0.4, 0.45), _BUS_QUARTER))   # inside an element
_BUS_AC_TOLERANCE = 1e-6       # the same system per order as magnetic_fields_ac_3d, two host factors
_BUS_EXACT_TOLERANCE = 1e-9    # terminal rows and the energy identity: round-off of the bordered factor
_BUS_FIELD_TOLERANCE = 1e-5    # float32 element fields and probe samples
_SAMPLE_VALUE, _MEAN_VALUE = 'J_sample', 'J_mean'


def _conductor_spec(drive):
    """The quarter busbar: magnetic_fields_ac_3d ('ac', voltage drive) or the periodic study with an offset sine
    'voltage' / 'current' drive, the harmonic analysis of J_x and a |J| probe."""
    ac = drive == 'ac'
    spec = bus_spec('voltage' if ac else drive, size=_BUS_QUARTER, faces=_BUS_FACES,
                    title=f'3D periodic steady state: solid conductor busbar ({drive})')
    if ac:
        return spec
    physics = spec.physics[0]
    physics.type = TRANSIENT_3D_TYPE_NAME
    del physics.settings['frequency']
    bus = next(feature for feature in physics.features if feature.type == 'solid_conductor')
    bus.params.update({'waveform': 'sine', 'frequency': BUS_FREQUENCY, 'phase': _BUS_PHASE, 'offset': _BUS_OFFSET})
    spec.geometry.append(GeometrySpec('inside', 'point', dict(zip('xyz', _BUS_POINT))))
    physics.features += [FeatureSpec('density', 'probe', ['inside'], {'component': 'J_abs'}),
                         FeatureSpec('harmonics', 'harmonic_analysis', [],
                                     {'period': 0.0, 'n_harmonics': 1, 'field': 'J_x'})]
    spec.study = _study(1)
    spec.derived_values = [_scalar_value(_LOSS_VALUE, 'eddy_loss'), _scalar_value(_INPUT_VALUE, 'input_energy'),
                           _scalar_value(_EDDY_VALUE, 'eddy_energy'),
                           DerivedValueSpec(_SAMPLE_VALUE, f'{_MAGNETIC}_J_x', ['bus'], 'mean'),
                           DerivedValueSpec(_MEAN_VALUE, f'{_MAGNETIC}_harmonic_dc', ['bus'], 'mean')]
    return spec


def _check_conductor(results_by_name):
    """Per drive: V_1 / I_1 against the AC impedance, the held drive, V_0 = R I_0, the eddy loss R I_0^2 + the AC loss
    per |I|^2, input = eddy energy; phi0 is linear along x, so the volume mean of J_x is I / cross-section: at the
    shown sample t = T and for the mean (harmonic_dc); the |J| probe at T against its harmonics."""
    checks = SubChecks()
    reference = results_by_name['ac'].result(_MAGNETIC, 'bus')
    impedance = result_impedance(reference)
    loss = _derived(results_by_name['ac'], _POWER_VALUE) / abs(complex_result(reference, 'current')) ** 2
    resistance = BUS_SIZE[0] / (BUS_SIGMA * BUS_SIZE[1] * BUS_SIZE[2])
    turn = cmath.exp(1j * math.radians(_BUS_PHASE))
    for drive, amplitude in (('voltage', BUS_VOLTAGE), ('current', BUS_CURRENT)):
        results = results_by_name[drive]
        phasors = {name: _phasors(results, f'bus_{name}') for name in ('current', 'voltage')}
        current, voltage = phasors['current'], phasors['voltage']
        measured = voltage[1] / current[1]
        checks.add_error(f'{drive}_impedance', abs(measured - impedance) / abs(impedance), _BUS_AC_TOLERANCE,
                         measured=[measured.real, measured.imag], expected=[impedance.real, impedance.imag])
        held = phasors[drive]
        checks.add_error(f'{drive}_held', max(abs(held[1] + 1j * amplitude * turn),
                                              abs(held[0] - _BUS_OFFSET * amplitude)) / amplitude,
                         _BUS_EXACT_TOLERANCE)
        checks.add_relative(f'{drive}_dc_resistance', voltage[0] / current[0], resistance, _BUS_EXACT_TOLERANCE)
        checks.add_relative(f'{drive}_eddy_loss', _derived(results, _LOSS_VALUE),
                            resistance * current[0] ** 2 + loss * abs(current[1]) ** 2, _BUS_AC_TOLERANCE)
        checks.add_relative(f'{drive}_balance', _derived(results, _INPUT_VALUE), _derived(results, _EDDY_VALUE),
                            _BUS_EXACT_TOLERANCE)
        section = BUS_SIZE[1] * BUS_SIZE[2]
        checks.add_relative(f'{drive}_sample_density', _derived(results, _SAMPLE_VALUE),
                            (current[0] + current[1].real) / section, _BUS_FIELD_TOLERANCE)
        checks.add_relative(f'{drive}_mean_density', _derived(results, _MEAN_VALUE), current[0] / section,
                            _BUS_FIELD_TOLERANCE)
        density = _phasors(results, 'density')
        checks.add_relative(f'{drive}_probe', last_value(results, _MAGNETIC, 'density'),
                            density[0] + density[1].real, _BUS_FIELD_TOLERANCE)
    return checks.result(resistance=resistance)


# ---- magnetic_periodic_3d_circuit ----
# The quarter busbar behind R1, L1 and a voltage of two levels: from a PULSE source ('pulse': a linear circuit, per
# harmonic) or a dc source and two complementary timed switches ('switched': the circuit in time; one on, one off:
# R0 = RON || ROFF at every instant). Both carry I_k = V_k / (R1 + R0 + j k w L1 + Z_k), V_k of the square wave, Z_k
# = V / I of the busbar driven by the same orders of a current ('reference'). 'coil': the half coil (mirror factor 2),
# its winding resistive, behind R and L at an offset sine
_CIRCUIT_HIGHEST = 3                               # orders 0 to 3 (the switched run warns: ripple above them)
_CIRCUIT_SOURCE, _CIRCUIT_RL = 1e-2, (1e-5, 2e-9)  # V; Ohm, H (the busbar: 8.6 uOhm at dc, w L 5 uOhm)
_CIRCUIT_SWITCH = (1e-6, 1.0)                      # RON, ROFF [Ohm]
_CIRCUIT_PULSE = (0.1, 0.3)                        # turn-on instant, on time / period
# 256 intervals per period: the order-3 collocation of order 3, (3 x 2 pi / 256)^3 / 72 = 6e-6
_CIRCUIT_TIME_POINTS = 64
_CIRCUIT_TOLERANCE = {'pulse': 1e-6, 'switched': 1e-4}   # pulse: the same matrices per order as the reference
_CIRCUIT_POWER_TOLERANCE = 1e-7                    # port power = eddy loss of the kept orders (each one's identity)
_COIL_SOURCE = (0.5, 1.0)                          # dc, sine [V] at _FREQUENCY
_COIL_SERIES = (5.0, 1e-5)                         # Ohm, H
_COIL_LOOP_TOLERANCE = 1e-8                        # voltages around the loop / source amplitude: round-off, Newton
_COIL_LINKAGE_TOLERANCE = 1e-5                     # flux linkage per ampere of orders 0 and 1 (gauge conditioning)


def _circuit_levels():
    """(R0, low, high level [V]) of the switches seen from their midpoint."""
    on, off = _CIRCUIT_SWITCH
    return on * off / (on + off), _CIRCUIT_SOURCE * on / (on + off), _CIRCUIT_SOURCE * off / (on + off)


def _circuit_netlist(case):
    period, (resistance, inductance) = 1.0 / BUS_FREQUENCY, _CIRCUIT_RL
    start, width = (share * period for share in _CIRCUIT_PULSE)
    timing = f'{start:.12g} 0 0 {width:.12g} {period:.12g}'
    if case == 'pulse':
        source, low, high = _circuit_levels()
        lines = [f'V1 a 0 PULSE({low:.12g} {high:.12g} {timing})']
        resistance = resistance + source
    else:
        on, off = _CIRCUIT_SWITCH
        lines = [f'.model bridge SW(RON={on:g} ROFF={off:g})', f'V1 s 0 DC {_CIRCUIT_SOURCE:g}',
                 f'S1 s a bridge PULSE(0 1 {timing})', f'S2 a 0 bridge PULSE(1 0 {timing})']
    return '\n'.join(lines + [f'R1 a b {resistance:.12g}', f'L1 b c {inductance:g}', 'X1 c 0 bus'])


def _circuit_spec(case):
    """The quarter busbar under the periodic study: driven by equal sines of every kept order and a mean of the current
    ('reference') or in the circuit of `case`."""
    reference = case == 'reference'
    spec = bus_spec('current' if reference else 'circuit', size=_BUS_QUARTER, faces=_BUS_FACES,
                    title=f'3D periodic steady state: busbar in a circuit ({case})')
    physics = spec.physics[0]
    physics.type = TRANSIENT_3D_TYPE_NAME
    del physics.settings['frequency']
    if reference:
        bus = next(feature for feature in physics.features if feature.type == 'solid_conductor')
        bus.params.update({'waveform': 'sum_of_sines', 'frequency': BUS_FREQUENCY, 'offset': 1.0,
                           'harmonics': '; '.join(f'{order} 1 0' for order in range(1, _CIRCUIT_HIGHEST + 1))})
    else:
        physics.features.append(FeatureSpec('loop', 'external_circuit', [], {'netlist': _circuit_netlist(case)}))
    physics.features.append(FeatureSpec('harmonics', 'harmonic_analysis', [], {
        'period': 1.0 / BUS_FREQUENCY, 'n_harmonics': _CIRCUIT_HIGHEST, 'field': 'J_x'}))
    spec.study = _study(_CIRCUIT_HIGHEST)
    if case == 'switched':
        spec.study.settings['time_points'] = _CIRCUIT_TIME_POINTS
    spec.derived_values = [_scalar_value(_LOSS_VALUE, 'eddy_loss')]
    return spec


def _coil_circuit_spec():
    spec = _coil_spec('linear', type_name=TRANSIENT_3D_TYPE_NAME, half=True)
    spec.title = '3D periodic steady state: half coil in a linear circuit'
    spec.materials.append(MaterialSpec('copper', properties={'sigma_dc': _SIGMA}, selection=['winding']))
    offset, amplitude = _COIL_SOURCE
    resistance, inductance = _COIL_SERIES
    physics = spec.physics[0]
    physics.features[0].params['drive'] = 'circuit'
    physics.features += [
        FeatureSpec('loop', 'external_circuit', [], {'netlist': '\n'.join((
            f'V1 a 0 SIN({offset:g} {amplitude:g} {_FREQUENCY:g})', f'R1 a b {resistance:g}',
            f'L1 b c {inductance:g}', 'X1 c 0 coil'))}),
        FeatureSpec('loop_current', 'circuit_probe', [], {'quantity': 'I(R1)'}),
        FeatureSpec('harmonics', 'harmonic_analysis', [],
                    {'period': 1.0 / _FREQUENCY, 'n_harmonics': 1, 'field': 'B_x'})]
    spec.study = _study(1)
    return spec


def _check_circuit(results_by_name):
    """Busbar: the current harmonics of both circuits against the closed form at the reference's impedances, the port
    power of the switched one against its eddy loss. Coil: the source against the drops of R1, L1 and the coil's own
    terminal voltage per order, the dc current, equal flux linkages per ampere at both orders, the probed period of the
    loop current and the shown sample (t = T) against the harmonics."""
    checks = SubChecks()
    reference = {name: _phasors(results_by_name['reference'], f'bus_{name}') for name in ('current', 'voltage')}
    source, low, high = _circuit_levels()
    resistance, inductance = _CIRCUIT_RL
    omega = 2.0 * math.pi * BUS_FREQUENCY
    start, stop = 2.0 * math.pi * _CIRCUIT_PULSE[0], 2.0 * math.pi * sum(_CIRCUIT_PULSE)
    expected = []
    for order in range(_CIRCUIT_HIGHEST + 1):
        level = (low + (high - low) * _CIRCUIT_PULSE[1] if order == 0 else
                 (high - low) * (cmath.exp(-1j * order * start) - cmath.exp(-1j * order * stop))
                 / (1j * order * math.pi))
        expected.append(level / (resistance + source + 1j * order * omega * inductance
                                 + reference['voltage'][order] / reference['current'][order]))
    for case, tolerance in _CIRCUIT_TOLERANCE.items():
        currents = _phasors(results_by_name[case], 'bus_current')
        for order, value in enumerate(expected):
            checks.add_error(f'{case}_current_order_{order}', abs(currents[order] - value) / abs(expected[1]),
                             tolerance, measured=abs(currents[order]), expected=abs(value))
    switched = results_by_name['switched']
    checks.add_relative('switched_port_power', switched.result(_MAGNETIC, 'loop')['field_power'],
                        _derived(switched, _LOSS_VALUE), _CIRCUIT_POWER_TOLERANCE)
    results = results_by_name['coil']
    signals = {name: _phasors(results, f'coil_{name}') for name in ('current', 'voltage', 'flux_linkage')}
    current = signals['current']
    resistance, inductance = _COIL_SERIES
    omega = 2.0 * math.pi * _FREQUENCY
    offset, amplitude = _COIL_SOURCE
    for order, drive in enumerate((offset, -1j * amplitude)):
        drop = (resistance + 1j * order * omega * inductance) * current[order] + signals['voltage'][order]
        checks.add_error(f'coil_loop_order_{order}', abs(drive - drop) / amplitude, _COIL_LOOP_TOLERANCE)
    table = results.result(_MAGNETIC, 'coil')
    checks.add_relative('coil_dc_current', current[0], offset / (resistance + float(table['resistance'])),
                        _COIL_LOOP_TOLERANCE)
    linkages = [signals['flux_linkage'][order] / current[order] for order in (0, 1)]
    checks.add_error('coil_linkage', abs(linkages[1] - linkages[0]) / abs(linkages[0]), _COIL_LINKAGE_TOLERANCE,
                     inductance=abs(linkages[0]))
    probe = results.result(_MAGNETIC, 'loop_current')
    worst = max((abs(float(value) - current[0] - (current[1] * cmath.exp(1j * omega * float(time))).real)
                 for time, value in zip(probe['t'], probe['values'])), default=math.inf)
    checks.add_error('coil_probe', worst / abs(current[1]), _COIL_LOOP_TOLERANCE, samples=len(probe['t']))
    checks.add_relative('coil_sample', table['current'], current[0] + current[1].real, _COIL_LOOP_TOLERANCE)
    return checks.result()


# ---- magnetic_periodic_3d_sector ----
# one antiperiodic 90 deg pole about the z edge, 2 x 2 x 2 cubes numbered at random (tied faces in every node order:
# two-entry rows of P), insulation all around: a copper block across the cuts, a saturating iron cube on one cut and a
# current-driven bar from z_lo to z_hi off the cuts, against the four poles
_SECTOR_CELL, _SECTOR_CELLS = 4e-3, 2              # m, cubes per axis
_SECTOR_SIGMA, _SECTOR_FREQUENCY = 5.8e7, 500.0    # S/m, Hz: skin depth 3 mm
_SECTOR_MU, _SECTOR_POLARIZATION = 100.0, 0.2      # iron: H at the knee 1.6 kA/m
_SECTOR_CURRENT, _SECTOR_OFFSET = 100.0, 0.5       # A, dc x the amplitude: H ~ 5 kA/m around the bar, all orders
_SECTOR_HIGHEST = 2
_SECTOR_GAUGE = 1e-6                               # gauge_regularization of the full box
_SECTOR_NEWTON = 1e-10
_SECTOR_TOLERANCE = 1e-7       # one discrete problem solved twice to _SECTOR_NEWTON (gauge conditioning)


def _sector_physics(mesh, signs, condition, gauge):
    """The solved model of len(signs) poles with alternating bar currents, showing t = T."""
    from ...fem.domain3d import TetrahedronDomain
    from .selftests_periodic_symmetry import _assign, _copy_mask
    from .solver_transient_fem3d import MagneticTransientFEMPhysics3D
    from .waveforms import Waveform
    copies = len(signs)
    x, y, z = np.floor(mesh.centroids().reshape(copies, -1, 3)[0] / _SECTOR_CELL).astype(int).T   # the drawn pole
    bar = (x == 1) & (y == 1)
    block, iron = (x == 0) & (y == 0) & (z == 0), (x == 1) & (y == 0) & (z == 0)
    arrays = {f'mu_dc_{axis}{axis}': np.where(iron, _SECTOR_MU, 1.0) for axis in 'xyz'}
    arrays.update({f'sigma_dc_{axis}{axis}': np.where(bar | block, _SECTOR_SIGMA, 0.0) for axis in 'xyz'})
    arrays['saturation_polarization'] = np.where(iron, _SECTOR_POLARIZATION, 0.0)
    domain = TetrahedronDomain(mesh, backend='cpu')
    _assign(domain, {name: np.tile(values, copies).astype(np.float32) for name, values in arrays.items()})
    physics = MagneticTransientFEMPhysics3D(domain, 1.0 / _SECTOR_FREQUENCY, gauge_regularization=gauge)
    if condition is not None:
        physics.add_periodic_condition(condition)
    waveform = Waveform('sine', _SECTOR_FREQUENCY, _BUS_PHASE, _SECTOR_OFFSET)
    for index, sign in enumerate(signs):
        physics.add_solid_conductor(f'bar{index}', _copy_mask(bar, index, copies), 'z_lo', 'z_hi', 'current',
                                    sign * _SECTOR_CURRENT, waveform)
    physics.finalize()
    physics.solve_periodic_steady_state({'highest_order': _SECTOR_HIGHEST, 'n_samples': 1,
                                         'newton_tolerance': _SECTOR_NEWTON})
    physics.select_periodic_sample(1)
    return physics


def _check_sector(_):
    """B and J per element at t = T turned by the copy's map x its sign, the bars' voltages x the sign, the period's
    energy, eddy loss and input energy (x 4) of the pole against the full box."""
    from ...fem.mesh3d import build_tetrahedron_mesh, structured_box_mesh
    from ...fem.periodic_constraints import SymmetryMap
    from ...fem.selftests_periodic_constraints import renumbered_mesh
    from .periodic import periodic_condition
    from .selftests_periodic_symmetry import _error, _merged
    side = _SECTOR_CELLS * _SECTOR_CELL
    drawn = structured_box_mesh(*[np.linspace(0.0, side, _SECTOR_CELLS + 1)] * 3)
    turn = SymmetryMap('rotation', angle=0.5 * math.pi, centre=(0.0, 0.0, 0.0), axis=2)
    maps, signs = [None] + [turn.power(index) for index in range(1, 4)], (1.0, -1.0, 1.0, -1.0)
    points, tets = _merged(drawn.points, drawn.tets.astype(np.int64), maps, _SECTOR_CELL)
    full_mesh = renumbered_mesh(build_tetrahedron_mesh(points, tets, window=(-side, -side, 0.0, side, side, side)), 3)
    mesh = renumbered_mesh(drawn, 7)
    condition = periodic_condition('pole', ['x_lo'], {
        'source_face': 'y_lo', 'periodicity': 'antiperiodic', 'transform': 'rotation', 'sector_angle': 90.0,
        'axis': 'z'}, mesh.window)
    # the gauge term is gauge nu0 / (mu_e (window diagonal)^2): scaled by 3 / 9, so that both hold the same one
    pole = _sector_physics(mesh, signs[:1], condition, _SECTOR_GAUGE / 3.0)
    full = _sector_physics(full_mesh, signs, None, _SECTOR_GAUGE)

    def vectors(physics, field):
        return np.stack([physics._element_values[f'{field}_{axis}'] for axis in 'xyz'], axis=1)

    checks = SubChecks()
    second = pole._reduction.second
    pairs = 0 if second is None else int(second[0].size)
    checks.add('two_term_ties', pairs > 0, pairs)
    potential = np.linalg.norm(full._steady_state.A, axis=1)
    checks.add_bound('second_harmonic', potential[2] / potential[1], 1e-4, at_least=True)   # the iron saturates
    for field in 'BJ':
        values = vectors(pole, field)
        expected = np.concatenate([sign * (values if symmetry is None else symmetry.vectors(values))
                                   for symmetry, sign in zip(maps, signs)])
        checks.add_error(f'{field}_elements', _error(vectors(full, field), expected), _SECTOR_TOLERANCE)
    checks.add_error('voltages', _error([bar.voltage for bar in full.conductors],
                                        [sign * pole.conductors[0].voltage for sign in signs]), _SECTOR_TOLERANCE)
    pole_scalars, full_scalars = pole.scalars(), full.scalars()
    for name in ('energy', 'eddy_loss', 'input_energy'):
        checks.add_relative(name, pole_scalars[name], full_scalars[name], _SECTOR_TOLERANCE)
    return checks.result(elements=[int(mesh.n_elements), int(full_mesh.n_elements)])


# ---- magnetic_periodic_3d_open_field ----
# An eighth of a conducting permeable cube in B_z at infinity (insulation planes x_lo and y_lo, the symmetry plane
# z_lo), two cells and a cell of air; beyond: two rows of infinite elements ('layer') or a BEM exterior on the air's
# faces ('exterior'). B_z(t) = B0 (offset + cos(w t)): per order the system of magnetic_fields_ac_3d with the same
# boundary, at w and (dc) at a frequency too low for eddy currents. 'coil': the voltage-driven coil of
# magnetic_periodic_3d_linear_ac with a BEM exterior on every window face (port responses beside the dense block, a dc
# current)
_OPEN_CELL, _OPEN_BLOCK, _OPEN_AIR, _OPEN_LAYER = 1e-4, 2, 1, 2   # m; cells along each axis
_OPEN_MATERIAL = {'mu_dc': 2.0, 'sigma_dc': 5.8e7}
_OPEN_FIELD, _OPEN_OFFSET = 1e-2, 0.5                 # T; dc x the amplitude
_OPEN_FREQUENCY, _OPEN_STATIC = 1e5, 1e-3             # Hz: skin depth 0.15 mm; (edge / skin depth)^2 = 4e-8
_OPEN_TOLERANCE = 1e-5         # as _AC_TOLERANCE: one system per order, gauge terms apart by 1 / mu_e; float32 fields
_OPEN_BALANCE = 1e-7           # |input - eddy| / eddy energy: the residual (the applied field's work at infinity)
_OPEN_BOUNDARIES = ('layer', 'exterior')
_BLOCK_VALUE, _LAYER_VALUE, _LAYER_MEAN_VALUE = 'Bz_block', 'Bz_layer', 'Bz_layer_dc'


def _open_field_spec(boundary, run):
    """The cube beside `boundary` under magnetic_fields_ac_3d ('ac', 'static') or the periodic study."""
    periodic, layered = run == 'periodic', boundary == 'layer'
    inner = (_OPEN_BLOCK + _OPEN_AIR) * _OPEN_CELL
    edge = inner + _OPEN_LAYER * _OPEN_CELL * layered
    field = {'B_x': 0.0, 'B_y': 0.0, 'B_z': _OPEN_FIELD}
    settings = {'discretization': 'linear', 'gauge_regularization': _QUIET_GAUGE}
    if periodic:
        field.update({'waveform': 'sine', 'frequency': _OPEN_FREQUENCY, 'phase': 90.0, 'offset': _OPEN_OFFSET})
    else:
        settings['frequency'] = _OPEN_FREQUENCY if run == 'ac' else _OPEN_STATIC
    features = [FeatureSpec('walls', 'magnetic_insulation', ['x_lo', 'y_lo']),
                FeatureSpec('mirror', 'symmetry', ['z_lo']), FeatureSpec('applied', 'external_field', ['all'], field)]
    geometry = [_box('block', (0.0,) * 3, (_OPEN_BLOCK * _OPEN_CELL,) * 3)]
    if layered:
        geometry += [_box('window_box', (0.0,) * 3, (edge,) * 3), _box('region', (0.0,) * 3, (inner,) * 3),
                     GeometrySpec('layer', 'difference', {'base': 'window_box', 'subtract': ['region']})]
        features.append(FeatureSpec('open', 'infinite_elements', ['layer'], {
            'geometry_type': 'cartesian', 'center_x': 0.0, 'center_y': 0.0, 'center_z': 0.0}))
    else:
        features.append(FeatureSpec('open', 'bem_exterior', []))
    if periodic:
        features.append(FeatureSpec('harmonics', 'harmonic_analysis', [],
                                    {'period': 0.0, 'n_harmonics': 1, 'field': 'B_z'}))
    spec = _ac_spec(f'3D periodic steady state: conducting cube in a field at infinity ({boundary}, {run})',
                    (edge,) * 3, features, _OPEN_CELL,
                    [MaterialSpec('metal', properties=_OPEN_MATERIAL, selection=['block'])], geometry, settings,
                    type_name=TRANSIENT_3D_TYPE_NAME if periodic else MAGNETIC_AC_3D_TYPE_NAME)
    component = f"{_MAGNETIC}_B_z{'' if periodic else '_re'}"
    spec.derived_values = [_scalar_value(_LOSS_VALUE, 'eddy_loss'), _scalar_value(_ENERGY_VALUE, 'energy'),
                           DerivedValueSpec(_BLOCK_VALUE, component, ['block'], 'mean')]
    if layered:
        spec.derived_values.append(DerivedValueSpec(_LAYER_VALUE, component, ['layer'], 'mean'))
    if periodic:
        spec.study = _study(1)
        spec.derived_values += [_scalar_value(_INPUT_VALUE, 'input_energy'), _scalar_value(_EDDY_VALUE, 'eddy_energy')]
        if layered:
            spec.derived_values.append(DerivedValueSpec(_LAYER_MEAN_VALUE, f'{_MAGNETIC}_harmonic_dc', ['layer'],
                                                        'mean'))
    return spec


def _open_runs():
    runs = {f'{boundary}_{run}': _open_field_spec(boundary, run) for boundary in _OPEN_BOUNDARIES
            for run in ('ac', 'static', 'periodic')}
    for name, drive in (('coil_ac', 'ac'), ('coil_periodic', 'voltage')):
        spec = _linear_spec(drive)
        spec.title = f'3D periodic steady state: coil with a conducting core in open space ({drive})'
        spec.physics[0].features.append(FeatureSpec('open', 'bem_exterior', []))
        runs[name] = spec
    return runs


def _check_open_field(results_by_name):
    """Per boundary: the eddy loss, the period-mean energy (peak phasors: the dc part 2 offset^2 x the 'static' run's
    time average) and at t = T the mean B_z of the block and (reduced field) of the layer, its dc part in the harmonic
    field, against magnetic_fields_ac_3d; the energy balance; the Newton steps. Coil: V_1 / I_1, the eddy loss, I_0 =
    V_0 / R."""
    checks = SubChecks()
    for boundary in _OPEN_BOUNDARIES:
        ac, static, results = (results_by_name[f'{boundary}_{run}'] for run in ('ac', 'static', 'periodic'))
        checks.add_relative(f'{boundary}_eddy_loss', _derived(results, _LOSS_VALUE), _derived(ac, _LOSS_VALUE),
                            _OPEN_TOLERANCE)
        checks.add_relative(f'{boundary}_energy', _derived(results, _ENERGY_VALUE), _derived(ac, _ENERGY_VALUE)
                            + 2.0 * _OPEN_OFFSET ** 2 * _derived(static, _ENERGY_VALUE), _OPEN_TOLERANCE)
        pairs = [(_BLOCK_VALUE, _BLOCK_VALUE, 1.0)]
        if boundary == 'layer':
            pairs += [(_LAYER_VALUE, _LAYER_VALUE, 1.0), (_LAYER_MEAN_VALUE, _LAYER_VALUE, 0.0)]
        for name, reference, alternating in pairs:
            expected = alternating * _derived(ac, reference) + _OPEN_OFFSET * _derived(static, reference)
            checks.add_error(f'{boundary}_{name}', abs(_derived(results, name) - expected) / _OPEN_FIELD,
                             _OPEN_TOLERANCE, measured=_derived(results, name), expected=expected)
        eddy = _derived(results, _EDDY_VALUE)
        checks.add_error(f'{boundary}_balance', abs(_derived(results, _INPUT_VALUE) - eddy) / eddy, _OPEN_BALANCE)
        counters = results.summary()['solvers'][_MAGNETIC]['counters']
        checks.add_bound(f'{boundary}_newton_steps', counters['periodic_newton_iterations'], 2)
    coil, reference = results_by_name['coil_periodic'], results_by_name['coil_ac'].result(_MAGNETIC, 'coil')
    impedance = result_impedance(reference)
    current, voltage = (_phasors(coil, f'coil_{name}') for name in ('current', 'voltage'))
    checks.add_error('coil_impedance', abs(voltage[1] / current[1] - impedance) / abs(impedance), _AC_TOLERANCE)
    loss = _derived(results_by_name['coil_ac'], _LOSS_VALUE) / abs(complex_result(reference, 'current')) ** 2
    checks.add_relative('coil_eddy_loss', _derived(coil, _LOSS_VALUE) / abs(current[1]) ** 2, loss, _AC_TOLERANCE)
    checks.add_relative('coil_dc_current', current[0],
                        _OFFSET * _VOLTAGE / float(coil.result(_MAGNETIC, 'coil')['resistance']), _DC_TOLERANCE)
    return checks.result()


# ---- magnetic_periodic_3d_core_loss ----
# magnetic_transient_3d_core_loss's air cubes (uniform B(t), exact in the edge space at either degree, one core_loss
# model each) with an offset: 'waveform' (linear elements) B = 1 T (sin + share sin 3) along its direction, whose loss
# is no closed form of a peak; 'rotating' (quadratic) a circular field, a second external field in quadrature
_CORE_THIRD, _CORE_OFFSET = 0.2, 0.3               # x the amplitude of 1 T
_CORE_ACROSS = (math.sqrt(0.5), -math.sqrt(0.5), 0.0)   # T, across _TR3_FIELD
# chords through 256 samples: <rate^2> low by (pi k / 256)^2 / 3, 4.5e-4 on a quarter of it at k = 3; the peak 1e-4
_CORE_TOLERANCE = 1e-3
_CORE_FIELD_TOLERANCE = 1e-5                       # the q_core field's integral (float32) against <feature>_loss
_CORE_REFERENCE_POINTS = 20000                     # trapezoids of smooth periodic integrands; |cos|^1.5: ~1e-9


def _core_spec(run, window=1.0):
    """window: the loss windows / the period of the drive."""
    spec = _transient_3d_spec()
    spec.title = f'3D periodic steady state: core loss of a uniform field ({run})'
    physics = spec.physics[0]
    applied = physics.features[0]
    applied.params['offset'] = _CORE_OFFSET
    if run == 'waveform':
        applied.params.update({'waveform': 'sum_of_sines', 'harmonics': f'1 1 0; 3 {_CORE_THIRD:g} 0'})
    else:
        physics.settings['discretization'] = 'quadratic'
        physics.features.append(FeatureSpec('quadrature', 'external_field', ['all'], {
            **dict(zip(('B_x', 'B_y', 'B_z'), _CORE_ACROSS)), 'waveform': 'sine', 'frequency': _TR3_FREQUENCY,
            'phase': 90.0}))
    for feature in physics.features:
        if feature.type == 'core_loss':
            feature.params['period'] = window / _TR3_FREQUENCY
    spec.study = _study(3)
    spec.derived_values += [DerivedValueSpec(f'Q_{name}', f'{_MAGNETIC}_q_core', [region], 'integral')
                            for name, _, region in _TR3_FEATURES]
    return spec


def _core_densities(run) -> dict:
    """{model: [W/m^3]} of the formulas (core_loss.py header) by trapezoids over the analytic waveform."""
    k_h, alpha, beta, k_c, k_e = (_COEFFICIENTS[key] for key in ('k_h', 'alpha', 'beta', 'k_c', 'k_e'))
    angle = 2.0 * math.pi / _CORE_REFERENCE_POINTS * np.arange(_CORE_REFERENCE_POINTS)
    if run == 'waveform':
        swing = float(np.ptp(np.sin(angle) + _CORE_THIRD * np.sin(3.0 * angle)))
        rate = np.abs(np.cos(angle) + 3.0 * _CORE_THIRD * np.cos(3.0 * angle))
    else:
        swing, rate = 2.0, np.ones(1)
    rate = 2.0 * math.pi * _TR3_FREQUENCY * rate

    def mean_cosine(power):
        return float(np.mean(np.abs(np.cos(angle)) ** power))

    igse = (k_h / ((2.0 * math.pi) ** alpha * mean_cosine(alpha) * 2.0 ** (beta - alpha))
            * swing ** (beta - alpha) * float(np.mean(rate ** alpha)))
    classical = k_c * float(np.mean(rate ** 2)) / (2.0 * math.pi ** 2)
    excess = k_e * float(np.mean(rate ** 1.5)) / ((2.0 * math.pi) ** 1.5 * mean_cosine(1.5))
    return {'steinmetz': k_h * _TR3_FREQUENCY ** alpha * (0.5 * swing) ** beta, 'igse': igse,
            'bertotti': igse + classical + excess}


def _check_core_loss(results_by_name):
    """Per run and model: <feature>_loss against the density x the cube, the q_core field's integral against it; the
    warning of a window of 1.5 periods."""
    from ...model.schema import get_registry
    from ...model.validate import validate
    checks = SubChecks()
    for run, results in results_by_name.items():
        densities = _core_densities(run)
        for name, model, region in _TR3_FEATURES:
            low, high = _TR3_CORES[region]
            volume = math.prod(b - a for a, b in zip(low, high))
            loss = _derived(results, f'P_{name}')
            checks.add_relative(f'{run}_{model}', loss, densities[model] * volume, _CORE_TOLERANCE)
            checks.add_relative(f'{run}_{model}_field', _derived(results, f'Q_{name}'), loss, _CORE_FIELD_TOLERANCE)
    issues = validate(_core_spec('waveform', window=1.5), get_registry())
    warnings = [issue.message for issue in issues if issue.level == 'warning']
    checks.add('window_warning', sum('no whole number of periods' in message for message in warnings)
               == len(_TR3_FEATURES), warnings=warnings)
    return checks.result()


PERIODIC_3D_CASES = (
    SelfTestCase(
        name='magnetic_periodic_3d_linear_ac',
        label='Periodic steady state 3D: coil with a conducting core against magnetic_fields_ac_3d',
        description=('periodic_steady_state (harmonic balance) of magnetic_fields_transient_3d on the '
                     'magnetic_ac_3d_coil_inductance layout (linear edge elements, '
                     f'{COARSE_COIL_CELL * 1e6:g} um Kuhn cubes) with core and winding at {_SIGMA:g} S/m, '
                     f'{_FREQUENCY:g} Hz: V / I and the eddy loss per |I|^2 of the coil driven by a sine current '
                     f'({_CURRENT:g} A) and by a voltage ({_VOLTAGE:g} V sine with a dc offset {_OFFSET:g}) against '
                     f'magnetic_fields_ac_3d on the same mesh, tolerance {_AC_TOLERANCE:g} (the same system per order '
                     f'but for the gauge scaling); the dc current against V_0 / R ({_DC_TOLERANCE:g}). Tolerances '
                     'uncalibrated.'),
        specs=lambda: {drive: _linear_spec(drive) for drive in ('ac', 'current', 'voltage')}, check=_check_linear),
    SelfTestCase(
        name='magnetic_periodic_3d_saturating',
        label='Periodic steady state 3D: saturating layer in a uniform sine field',
        description=('periodic_steady_state (odd harmonics to '
                     f'{_HIGHEST}) of the magnetic_transient_3d_saturation layer (mu_dc {_SAT_PERMEABILITY:g}, '
                     f'saturation_polarization {_SAT_POLARIZATION:g} T, H0 {_SAT_FIELD:g} A/m, {_SAT_FREQUENCY:g} Hz): '
                     'H_x is uniform, so the (H, B) samples of the B-H loop lie on the closed curve '
                     f'({_LAW_TOLERANCE:g}), the harmonics of H are those of the applied field, the probe table those '
                     f'of the B samples and the work per period is 0 ({_FIELD_TOLERANCE:g}); with '
                     f'{_IRON_SIGMA:g} S/m the input energy per period equals the eddy loss '
                     f'({_BALANCE_TOLERANCE:g}: aliasing). Tolerances uncalibrated.'),
        specs=lambda: {'insulating': _saturating_spec(False), 'conducting': _saturating_spec(True)},
        check=_check_saturating),
    SelfTestCase(
        name='magnetic_periodic_3d_hysteresis',
        label='Periodic steady state 3D: Jiles-Atherton loops and a nonlinear magnet in a uniform field',
        description=('periodic_steady_state (orders to '
                     f'{_HIGHEST}) of non-conducting layers in a uniform H_x of {_JA_FREQUENCY:g} Hz on Kuhn cubes of '
                     f'{_JA_CELL * 1e3:g} mm: a Jiles-Atherton layer ({_JA}) at 1000 sin A/m (quadratic elements, odd '
                     'orders) and at 500 + 400 sin A/m (linear elements) beside a magnet against the field, driven '
                     'past its knee. H_x is the applied field in every layer '
                     f'({_DRIVE_TOLERANCE:g}: gauge), so B, the loop area and hysteresis_energy are those of the '
                     f'scalar law, integrated here on its own ({_LOOP_TOLERANCE:g}: truncation), and the magnet lies '
                     f'on the recoil line through its lowest field ({_DRIVE_TOLERANCE:g}); the energy balance '
                     f'({_LOOP_BALANCE:g}); the vector model and an initial magnetisation are refused. Tolerances '
                     'uncalibrated.'),
        specs=lambda: {case: _loop_spec(case) for case in _LOOP_CASES}, check=_check_loops),
    SelfTestCase(
        name='magnetic_periodic_3d_solid_conductor',
        label='Periodic steady state 3D: solid conductor with terminals against magnetic_fields_ac_3d',
        description=('periodic_steady_state of a quarter of the magnetic_ac_3d_solid_conductor busbar (symmetry and '
                     f'antisymmetry plane: current and voltage factor 2) at {BUS_FREQUENCY:g} Hz, driven by an offset '
                     'sine voltage and by an offset sine current: V / I and the ac part of the eddy loss against '
                     f'magnetic_fields_ac_3d on the same mesh ({_BUS_AC_TOLERANCE:g}), the drives held, V_0 / I_0 = L '
                     f'/ (sigma W d) and input = eddy energy ({_BUS_EXACT_TOLERANCE:g}), the mean J_x = I / (W d) of '
                     'the shown sample and of the harmonic analysis, a |J| probe against its harmonics '
                     f'({_BUS_FIELD_TOLERANCE:g}: float32). Tolerances uncalibrated.'),
        specs=lambda: {drive: _conductor_spec(drive) for drive in ('ac', 'voltage', 'current')},
        check=_check_conductor),
    SelfTestCase(
        name='magnetic_periodic_3d_circuit',
        label='Periodic steady state 3D: solid conductor and coil in external circuits',
        description=('periodic_steady_state of the quarter busbar (current and voltage factor 2) behind R and L at a '
                     f'two-level voltage, orders 0 to {_CIRCUIT_HIGHEST}: a PULSE source (circuit per harmonic) '
                     'and a dc source with two complementary timed switches (circuit in time) against V_k / (R + j k w '
                     'L + Z_k) with Z_k = V / I of the current-driven busbar, tolerances '
                     f"{_CIRCUIT_TOLERANCE['pulse']:g} and {_CIRCUIT_TOLERANCE['switched']:g} of the fundamental "
                     '(collocation in time); the switched port power equals the eddy loss '
                     f'({_CIRCUIT_POWER_TOLERANCE:g}). The half coil (mirror factor 2) behind R and L at an offset '
                     f'sine: the loop voltages per order, the dc current ({_COIL_LOOP_TOLERANCE:g}), one flux linkage '
                     f'per ampere at both orders ({_COIL_LINKAGE_TOLERANCE:g}), the circuit_probe period and the shown '
                     'sample against the harmonics. Tolerances uncalibrated.'),
        specs=lambda: {**{case: _circuit_spec(case) for case in ('reference', 'pulse', 'switched')},
                       'coil': _coil_circuit_spec()}, check=_check_circuit),
    SelfTestCase(
        name='magnetic_periodic_3d_sector',
        label='Periodic steady state 3D: antiperiodic sector vs the full box',
        description=(f'CPU, scripted: harmonic balance (orders 0 to {_SECTOR_HIGHEST}) of one 90 deg antiperiodic pole '
                     f'({_SECTOR_CELLS} cubes of {_SECTOR_CELL * 1e3:g} mm per axis, nodes numbered at random, '
                     'quadratic edge elements) with a copper block across the cuts, a saturating iron cube on a cut '
                     f'and a bar with a set current ({_SECTOR_CURRENT:g} A sine with an offset at '
                     f'{_SECTOR_FREQUENCY:g} Hz), against the full box of its four copies with alternating currents: B '
                     'and J per element, the bar voltages, energy, eddy loss and input energy (x 4) agree within '
                     f'{_SECTOR_TOLERANCE:g} (uncalibrated: one discrete problem solved twice).'),
        specs=lambda: {}, check=_check_sector, max_wall_time=60.0),
    SelfTestCase(
        name='magnetic_periodic_3d_open_field',
        label='Periodic steady state 3D: infinite elements and a BEM exterior against magnetic_fields_ac_3d',
        description=('periodic_steady_state (orders 0 and 1) with both open boundaries. An eighth of a cube '
                     f'({_OPEN_MATERIAL}, edge {2 * _OPEN_BLOCK * _OPEN_CELL * 1e3:g} mm, linear edge elements of '
                     f'{_OPEN_CELL * 1e3:g} mm) in B_z = {_OPEN_FIELD:g} T ({_OPEN_OFFSET:g} + cos) at '
                     f'{_OPEN_FREQUENCY:g} Hz applied at infinity, beside {_OPEN_LAYER} rows of cartesian infinite '
                     'elements or a bem_exterior: the eddy loss, the mean energy (the scattered field\'s outside), the '
                     'mean B_z of the cube and of the layer (its reduced field) at t = T against magnetic_fields_ac_3d '
                     f'at that frequency and at {_OPEN_STATIC:g} Hz for the dc part ({_OPEN_TOLERANCE:g}), input = '
                     f'eddy energy ({_OPEN_BALANCE:g}), at most two Newton steps. The voltage-driven coil of '
                     'magnetic_periodic_3d_linear_ac with a bem_exterior: V / I, the eddy loss and the dc current. '
                     'Tolerances uncalibrated.'),
        specs=_open_runs, check=_check_open_field),
    SelfTestCase(
        name='magnetic_periodic_3d_core_loss',
        label='Periodic steady state 3D: core loss of a distorted and of a rotating uniform field',
        description=('periodic_steady_state of the air cubes of magnetic_transient_3d_core_loss, one core_loss model '
                     f'each (steinmetz, igse, bertotti; {_COEFFICIENTS}): B = 1 T ({_CORE_OFFSET:g} + sin + '
                     f'{_CORE_THIRD:g} sin 3) at {_TR3_FREQUENCY:g} Hz (linear elements) and a circular field of 1 T '
                     'with an offset (quadratic elements): each <feature>_loss against the formulas integrated over '
                     f'the analytic waveform x the cube volume ({_CORE_TOLERANCE:g}: sampling of the period), the '
                     f'integral of q_core against it ({_CORE_FIELD_TOLERANCE:g}: float32); a window of 1.5 periods '
                     'gives a validation warning. Tolerances uncalibrated.'),
        specs=lambda: {run: _core_spec(run) for run in ('waveform', 'rotating')}, check=_check_core_loss),
)
