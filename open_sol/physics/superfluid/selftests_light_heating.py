"""Self-tests of light that heats a superfluid film (light_heating): a strip whose light warms the film itself against
the 3 x 3 matrix of a plane wave, and one on a solid of one temperature against its own driven response."""
# Strip of selftests_thermal, light 1 + cos(k x), k = 2 pi / L, so light, heat and waves have the parts 1 and cos(k x)
# alone. With d/dt x = M x + b per photon, x = (phi, eta, theta), mu = hbar G / (rho A) and q = P / A on the area A, G
# the shift of the whole film per thickness, P = hbar omega_L kappa_abs:
#   b_rp = -mu (1, K / rho, L* K / C),  b_q = (0, 0, q / C),  zeta = l . b_q / l . b_rp  (l: left vector of M)
#   d omega_c per photon = G (eta_0 + eta_k / 2),  eta = [(j omega - M)^-1 (b_rp + b_q)]_eta at wavenumber 0 and k.
# Steady, no net evaporation: theta = q / (G_s + gas) + q cos(k x) / (G_s + gas + kappa d k^2 + K (L* + T0 s)^2 / T0).
import math

import numpy as np

from ...core.constants import HBAR
from ...model.schema import FREQUENCY_RESPONSE_STUDY, OPTOMECHANICS_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import FeatureSpec, GeometrySpec, StudySpec
from .selftests_thermal import (_CAPACITY, _ENTROPY, _LENGTH, _LOSSES, _PHYSICS, _RHO, _TEMPERATURE, _THICKNESS,
                                _coefficients, _matrix, _model_spec, _wave, _wavenumber)

_TWO_PI = 2.0 * math.pi
_CELLS, _ACROSS, _OPTICAL, _SHIFT = 40, 3e-6, 1.934e14, -3.0e18
_LINEWIDTH, _ABSORPTION = 1.0e8, 5.0e6                 # [Hz]
_PHOTONS, _DETUNING, _MODULATION = 5.0, 0.5, 0.1
_TOLERANCE = 1e-5                                     # quadratic cells: (k h)^4 / 1440 = 4e-7, x Q = 75 on resonance
_HEAT = {'surface_share': 1.0, 'surface_heat_to': 'film', 'absorption_rate': _ABSORPTION}
_SOLID = {'solid_heat_capacity': 3e-14, 'solid_conductance': 1e-8, 'surface_share': 0.5, 'absorption_rate': _ABSORPTION}
_AROUND = 2.0 * np.cos(math.pi * (np.arange(9) + 0.5) / 9)         # driven frequencies beside the wave, in half widths


def _strip(title, number, heating, frequencies=(), pattern=f'1 + cos({2.0 * math.pi / _LENGTH!r} * x)', half=False):
    """The strip with typed light and the light_heating params (None: without); driven at `frequencies` [Hz], or its
    wave nearest the wave `number`; half: only the left half touches the solid."""
    omega = _wave(_wavenumber(number), _coefficients(**_LOSSES['all']))[0]
    features = [
        FeatureSpec('lamp', 'typed_optical_resonance', params={
            'optical_frequency': _OPTICAL, 'shift_per_thickness': _SHIFT, 'linewidth': _LINEWIDTH,
            'width_across': _ACROSS, 'light_profile': pattern}),
        FeatureSpec('g0', 'optomechanical_coupling', params={'typed_resonance': f'{_PHYSICS}.lamp'})]
    if heating is not None:
        features.append(FeatureSpec('hot', 'light_heating', params=heating))
    study = StudySpec(type=OPTOMECHANICS_STUDY, settings={'n_mechanical_modes': 1})
    if len(frequencies):
        features.append(FeatureSpec('laser', 'light_drive', params={
            'photon_number': _PHOTONS, 'detuning': _DETUNING, 'modulation': _MODULATION}))
        study = StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings={'frequencies': [float(f) for f in frequencies]})
    spec = _model_spec(title, features, study, omega.real / _TWO_PI)
    spec.meshes[0].dx = _LENGTH / _CELLS
    if half:
        spec.geometry.append(GeometrySpec('left', 'rectangle', {'x0': 0.0, 'x1': 0.5 * _LENGTH, 'y0': 0.0, 'y1': 1.0}))
        next(entry for entry in spec.physics[0].features if entry.type == 'substrate_conductance').selection = ['left']
    return spec


def _around(number) -> np.ndarray:
    omega = _wave(_wavenumber(number), _coefficients(**_LOSSES['all']))[0]
    return np.sort(omega.real + _AROUND * omega.imag) / _TWO_PI


def _specs():
    tilted = {'pattern': f'1 + x / {_LENGTH!r}', 'half': True}
    return {'waves': _strip('light that heats a film', 2, _HEAT),
            'driven': _strip('light that heats a driven film', 2, _HEAT, _around(2)),
            'solid': _strip('light that heats a solid under half a film', 1, _SOLID, **tilted),
            'solid_driven': _strip('the same, driven', 1, _SOLID, _around(1), **tilted),
            'unheated': _strip('light alone', 1, None, **tilted),
            'no_heat': _strip('light that is stated not to heat', 1, {'absorption_rate': 0.0}, **tilted)}


def _row(results) -> dict:
    table = results.result(_PHYSICS, 'g0')
    return dict(zip(table['columns'], table['rows'][0]))


def _driven(results) -> tuple:
    """(omega [rad/s], loop gain, relative change of the photon number) of the laser result."""
    found = results.result(_PHYSICS, 'laser')
    series = found['series']
    return (_TWO_PI * np.asarray(found['x']), *(np.asarray(series[f'{name}_re']) + 1j * np.asarray(series[f'{name}_im'])
                                                for name in ('loop_gain', 'photon_modulation')))


def _check(results_by_name):
    from ...model.definition_quantum import LIGHT_HEATING_COLUMNS
    from .light_heating import modulation_response, photon_response
    checks, k, coefficients = SubChecks(), _wavenumber(2), _coefficients(**_LOSSES['all'])
    area, power = _LENGTH * _ACROSS, HBAR * _TWO_PI * _OPTICAL * _TWO_PI * _ABSORPTION
    pull, mobility = _TWO_PI * _SHIFT, coefficients['mobility']
    push = -HBAR * pull / (_RHO * area) * np.array([1.0, mobility / _RHO, coefficients['heat'] * mobility / _CAPACITY])
    warmth = np.array([0.0, 0.0, power / (area * _CAPACITY)])

    # the wave cos(k x)
    values, left = np.linalg.eig(_matrix(k, coefficients).T)
    vector = left[:, int(np.argmax(values.imag))]
    zeta, row = (vector @ warmth) / (vector @ push), _row(results_by_name['waves'])
    checks.add_error('force_ratio', abs((row['heat_in_phase'] - 1j * row['heat_delayed']) / zeta - 1.0), _TOLERANCE,
                     zeta=[zeta.real, zeta.imag])
    checks.add_relative('absorbed_power', row['absorbed_power_per_photon'], power, 1e-12)
    leak = coefficients['gas'] + coefficients['conductance']
    exchange = mobility * (coefficients['heat'] + _TEMPERATURE * _ENTROPY) ** 2 / _TEMPERATURE
    rise = power / area * (1.0 / leak + 1.0 / (leak + coefficients['conductivity'] * _THICKNESS * k ** 2 + exchange))
    checks.add_relative('steady_heating', row['heating_per_photon'], rise, 1e-4)

    # light in the loop, driven
    omega, gain, photons = _driven(results_by_name['driven'])
    kappa = _TWO_PI * _LINEWIDTH
    matrices = (1.0, _matrix(0.0, coefficients)), (0.5, _matrix(k, coefficients))
    shifts = pull * np.array([sum(weight * np.linalg.solve(1j * w * np.eye(3) - matrix, push + warmth)[1]
                                  for weight, matrix in matrices) for w in omega])
    expected = _PHOTONS * photon_response(omega, kappa, _DETUNING * kappa) * shifts
    checks.add_error('loop_gain', float(np.abs(gain - expected).max() / np.abs(expected).max()), 10.0 * _TOLERANCE)
    modulated = _MODULATION * modulation_response(omega, kappa, _DETUNING * kappa) / (1.0 - expected)
    checks.add_error('photon_modulation', float(np.abs(photons / modulated - 1.0).max()), 10.0 * _TOLERANCE)

    # a solid with a temperature of its own: residue of the driven response at the wave, against the table
    row = _row(results_by_name['solid'])
    wave = _TWO_PI * row['frequency'] * (1.0 + 0.5j / row['mechanical_quality'])
    omega, gain, _ = _driven(results_by_name['solid_driven'])
    residue = gain / (_PHOTONS * photon_response(omega, kappa, _DETUNING * kappa)) * (omega - wave)
    fit = np.polyfit((omega - wave.real) / wave.imag, residue, 6)
    ratio = 1.0 + row['heat_in_phase'] - 1j * row['heat_delayed']
    found = np.polyval(fit, 1j) / (_TWO_PI * row['g0']) ** 2
    checks.add('solid_matters', abs(ratio) > 10.0, abs(ratio))
    checks.add_error('force_from_solid', abs(found / ratio - 1.0), 3e-4, found=[found.real, found.imag])  # g0: 1 / Q^2

    # stated: no heat
    plain, stated = (results_by_name[name].result(_PHYSICS, 'g0') for name in ('unheated', 'no_heat'))
    count = len(plain['columns'])
    checks.add('older_columns', stated['columns'] == [*plain['columns'], *(name for name, _ in LIGHT_HEATING_COLUMNS)]
               and np.array_equal(np.array(plain['rows'], dtype=float),
                                  np.array(stated['rows'], dtype=float)[:, :count], equal_nan=True))
    row = _row(results_by_name['no_heat'])
    checks.add('no_heat', [row[name] for name, _ in LIGHT_HEATING_COLUMNS[:4]] == [0.0] * 4
               and stated['heat_stated'] is True and 'heat_stated' not in plain)
    return checks.result()


LIGHT_HEATING_CASES = (
    SelfTestCase(
        'superfluid_film_light_heating', 'Superfluid film: heat of the absorbed light (1D)',
        'Typed light 1 + cos(2 pi x / L) on a strip that heats the film: force of the heat on the wave against '
        'radiation pressure, steady heating per photon, and the loop light -> heat -> film -> light at driven '
        'frequencies, all against the 3 x 3 matrix of the plane wave. A solid of one temperature under half of the '
        'film: the force in the table is that of the driven response. absorption_rate 0 leaves every older column of '
        'the table bit for bit.',
        _specs, _check, backends=('cpu',)),
)
