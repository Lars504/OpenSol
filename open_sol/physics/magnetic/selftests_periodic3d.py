"""Self-tests of the periodic_steady_state study of magnetic_fields_transient_3d (harmonic balance, periodic_fem3d.py):
a linear conducting core in a resistive coil, driven by a current and by a voltage, against the impedance and the loss
of magnetic_fields_ac_3d on the same mesh; a saturating layer in a uniform sine field, whose H and B(H) are known at
every time, and the same layer conducting (energy balance). Specs built fresh; registered by definition_transient3d."""
import numpy as np

from ...model.schema import PERIODIC_STEADY_STATE_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import FeatureSpec, MaterialSpec, StudySpec
from .selftests_ac_fem3d import COARSE_COIL_CELL, MAGNETIC_AC_3D_TYPE_NAME, _coil_spec, complex_result, result_impedance
from .selftests_periodic import _phasors
from .selftests_transient3d import (_QUIET_GAUGE, _SAT_FIELD, _SAT_FREQUENCY, _SAT_PERMEABILITY, _SAT_POLARIZATION,
                                    TRANSIENT_3D_TYPE_NAME, _derived, _saturation_flux, _saturation_spec, _scalar_value)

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
)
