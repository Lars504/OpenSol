"""Self-tests of light that heats a superfluid film (light_heating): a strip whose light warms the film itself against
the 3 x 3 matrix of a plane wave, one on a solid of one temperature and a warm disk with a vortex against their own
driven responses, the film at rest under the steady heat of the light (light_rest) against its balances and a film whose
temperature is typed, and a wave that grows in the light over time."""
# Strip of selftests_thermal, light 1 + cos(k x), k = 2 pi / L, so light, heat and waves have the parts 1 and cos(k x)
# alone. With d/dt x = M x + b per photon, x = (phi, eta, theta), mu = hbar G / (rho A) and q = P / A on the area A, G
# the shift of the whole film per thickness, P = hbar omega_L kappa_abs:
#   b_rp = -mu (1, K / rho, L* K / C),  b_q = (0, 0, q / C),  zeta = l . b_q / l . b_rp  (l: left vector of M)
#   d omega_c per photon = G (eta_0 + eta_k / 2),  eta = [(j omega - M)^-1 (b_rp + b_q)]_eta at wavenumber 0 and k.
# Steady, no net evaporation: theta = q / (G_s + gas) + q cos(k x) / (G_s + gas + kappa d k^2 + K (L* + T0 s)^2 / T0).
#
# In time, no evaporation (K = 0), light at once: H(omega) = G eta_k / 2 with b_rp + b_q times n = n_m / (1 + (2 D /
# kappa)^2), D = Delta - n H(0). The wave is the root of 1 = n chi H, chi = 2 D / ((kappa / 2)^2 + D^2), and the run
# has it at (2 / a) tan(omega a / 2). Steady swing: quantum_seam.oscillation_in_prompt_light (light without delay).
# The solid under all of the film has one temperature: it only warms, to n P / K in the end.
import math

import numpy as np

from ...core.constants import HBAR, TRIANGLE_MESH
from ...model.schema import FREQUENCY_RESPONSE_STUDY, OPTOMECHANICS_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import DomainSpec, FeatureSpec, GeometrySpec, MeshSpec, StudySpec
from .selftests_thermal import (_ALPHA, _CAPACITY, _CONDUCTANCE, _ENTROPY, _FRACTION, _LENGTH, _LOSSES, _PHYSICS, _RHO,
                                _TEMPERATURE, _THICKNESS, _Liquid, _coefficients, _matrix, _model_spec, _wave,
                                _wavenumber)

_TWO_PI = 2.0 * math.pi
_CELLS, _ACROSS, _OPTICAL, _SHIFT = 40, 3e-6, 1.934e14, -3.0e18
_LINEWIDTH, _ABSORPTION = 1.0e8, 5.0e6                 # [Hz]
_PHOTONS, _DETUNING, _MODULATION = 5.0, 0.5, 0.1
_TOLERANCE = 1e-5                                     # quadratic cells: (k h)^4 / 1440 = 4e-7, x Q = 75 on resonance
_HEAT = {'surface_share': 1.0, 'surface_heat_to': 'film', 'absorption_rate': _ABSORPTION}
_SOLID = {'solid_heat_capacity': 3e-14, 'solid_conductance': 1e-8, 'surface_share': 0.5, 'absorption_rate': _ABSORPTION}
_DISK, _DISK_WAVE = 5e-6, (1.539e5, 1.18e3)            # radius; its wave [Hz], frequency and width
_DISK_WARM = 500.0             # photons whose steady heat the disk has: its halves then differ by 0.2 mK
_APART = 1.5                   # x the largest element: from here on its film at rest is compared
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


def _disk(title, frequencies=()):
    """A vortex on a disk warmed by steady light, away from the line in the middle, right of which little heat gets from
    the solid into the film, and from the crests of the light."""
    spec = _strip(title, 1, {**_SOLID, 'steady_photons': _DISK_WARM}, frequencies,
                  pattern=f'1 + x / {_DISK!r} + (y / {_DISK!r})**2')
    spec.domain = DomainSpec(size_x=2.2 * _DISK, size_y=2.2 * _DISK)
    spec.geometry = [GeometrySpec('disk', 'circle', {'cx': 1.1 * _DISK, 'cy': 1.1 * _DISK, 'r': _DISK}),
                     *(GeometrySpec(name, 'rectangle', {'x0': low * _DISK, 'x1': (low + 1.1) * _DISK,
                                                        'y0': 0.0, 'y1': 2.2 * _DISK})
                       for name, low in (('left', 0.0), ('right', 1.1)))]
    spec.meshes = [MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=0.2 * _DISK)]
    film = spec.physics[0]
    film.settings['target_frequency'] = _DISK_WAVE[0]
    for name, selection in (('coating', 'disk'), ('contact', 'left')):
        next(entry for entry in film.features if entry.name == name).selection = [selection]
    next(entry for entry in film.features if entry.name == 'lamp').params.pop('width_across')
    film.features += [
        FeatureSpec('weak_contact', 'substrate_conductance', ['right'], {'conductance': 0.3 * _CONDUCTANCE}),
        FeatureSpec('vortex', 'vortex', params={'positions': [[1.4 * _DISK, 1.3 * _DISK]], 'quantum_number': 10})]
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
            'flow': _disk('light that heats a solid under a film that flows'),
            'flow_driven': _disk('the same, driven', _DISK_WAVE[0] + 0.5 * _DISK_WAVE[1] * np.sort(_AROUND)),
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

    # a solid with a temperature of its own, without and with a flow: residue of the driven response at the wave against
    # the table (in the flow the wave itself as its left vector would give the force of the reversed flow, far off)
    for name in ('solid', 'flow'):
        row = _row(results_by_name[name])
        wave = _TWO_PI * row['frequency'] * (1.0 + 0.5j / row['mechanical_quality'])
        omega, gain, _ = _driven(results_by_name[f'{name}_driven'])
        residue = gain / (_PHOTONS * photon_response(omega, kappa, _DETUNING * kappa)) * (omega - wave)
        fit = np.polyfit((omega - wave.real) / wave.imag, residue, 6)
        ratio = 1.0 + row['heat_in_phase'] - 1j * row['heat_delayed']
        found = np.polyval(fit, 1j) / (_TWO_PI * row['g0']) ** 2
        checks.add(f'{name}_matters', abs(ratio) > 10.0, abs(ratio))
        checks.add_error(f'force_from_{name}', abs(found / ratio - 1.0), 3e-4,                       # g0: 1 / Q^2
                         found=[found.real, found.imag])

    # heat and flow in the film at rest, each once: -alpha / h^3 - (sigma / rho) lap h = mu_0 - (rho_s / rho) v0^2 / 2
    # + s (T - T0), weakly, by the test functions that end _APART element sizes from the vortex: the elements around it
    # carry the rest of its pressure (vortex_dent)
    film = results_by_name['flow'].session.physics[_PHYSICS]
    space, warm, height = film.static_space, film.film_heat.surface_temperature, film.profile.thickness
    apart = np.linalg.norm(space.points - film.vortices.present.positions[0], axis=-1).min(axis=1)
    beside = space.element_dofs[apart < _APART * film.element_sizes.max()]
    chosen = np.setdiff1d(np.arange(space.n_dofs), beside)
    terms = np.stack([space.load(values)[chosen] for values in (
        np.ones(space.weights.shape), 0.5 * (film.vortices.velocity(space) ** 2).sum(axis=-1),
        space.values_at_quadrature(warm[space.dof_entities] - _TEMPERATURE))], axis=1)
    pulled = (space.load(-_ALPHA / space.values_at_quadrature(height) ** 3)
              + film.helium.surface_tension / _RHO * (space.stiffness() @ height))[chosen]
    (_, thins, thickens), *_ = np.linalg.lstsq(terms / np.abs(terms).max(axis=0), pulled, rcond=None)
    thins, thickens = (value / np.abs(terms[:, k]).max() for k, value in ((1, thins), (2, thickens)))
    checks.add('film_beside_the_vortex', len(chosen) > 0.3 * space.n_dofs, [len(chosen), space.n_dofs])
    checks.add_relative('flow_at_rest', thins, -_FRACTION, 0.01)
    checks.add_relative('heat_at_rest', thickens, _ENTROPY, 0.01)

    # stated: no heat
    plain, stated = (results_by_name[name].result(_PHYSICS, 'g0') for name in ('unheated', 'no_heat'))
    count = len(plain['columns'])
    checks.add('older_columns', stated['columns'] == [*plain['columns'], *(name for name, _ in LIGHT_HEATING_COLUMNS)]
               and np.array_equal(np.array(plain['rows'], dtype=float),
                                  np.array(stated['rows'], dtype=float)[:, :count], equal_nan=True))
    row = _row(results_by_name['no_heat'])
    checks.add('no_heat', [row[name] for name, _ in LIGHT_HEATING_COLUMNS[:4]] == [0.0] * 4
               and stated['heat_stated'] is True and 'heat_stated' not in plain)
    left_out = [any('Its heat pushes the waves too' in note for note in table['notes']) for table in (plain, stated)]
    checks.add('says_heat_left_out', left_out == [True, False], left_out)
    return checks.result()


# ---- at rest under steady light: even light, 12 nm at 0.6 K over gas of a fixed pressure, helium of the tables
# mu_0 of the filling, T of the film, nu and b of evaporation.gas_law, all per area:
#   fed       -alpha / h^3 = mu_0 + int s dT,   heat = G (T - T0) + q(T) with the gas of the cold film
#   isolated  no net evaporation, tau^2 exp(b(mu) (1 - 1 / tau)) = exp((mu_0 - mu) / (R T0)),
#             -alpha / h^3 = mu + int s dT,   heat = G (T^4 - T0^4) / (4 T0^3) + 2 R nu (T - T0), a conductance that
#             grows as T^3;   its waves are those of a film with this thickness, T and G (T / T0)^3 typed ('typed')
#   held      a held amount of helium that does not evaporate keeps its thickness,   heat = G (T - T0)
_COLD, _CONTACT, _RESTING = 0.6, 2.0, {'fed': 40.0, 'isolated': 0.02, 'solid': 1.0, 'held': 0.02}       # photons
_LEVEL = -_ALPHA / (12e-9) ** 3
_PHOTON_FLUX = HBAR * _TWO_PI ** 2 * _OPTICAL * _ABSORPTION / (_LENGTH * _ACROSS)          # [W/m^2] heat of a photon


def _gas_constant() -> float:
    from .helium_data import SPECIFIC_GAS_CONSTANT
    return SPECIFIC_GAS_CONSTANT


def _cold_gas(level) -> tuple:
    """(nu, b) at T0 of a film whose chemical potential is `level`."""
    from . import helium_data
    from .evaporation import gas_law
    vapour = float(helium_data.latent_heat(_COLD)), float(helium_data.vapour_pressure(_COLD)), 1.0
    return gas_law(_COLD, vapour, float(helium_data.entropy(_COLD)), level)


def _fountain(film) -> float:
    from . import helium_data
    return float(helium_data.entropy_integral(film) - helium_data.entropy_integral(_COLD))


def _isolated_level(film) -> float:
    level, warmer, thermal = _LEVEL, film / _COLD, _gas_constant() * _COLD
    for _ in range(80):
        level = _LEVEL - thermal * (2.0 * math.log(warmer) + _cold_gas(level)[1] * (1.0 - 1.0 / warmer))
    return level


def _isolated_film() -> float:
    from scipy.optimize import brentq
    gas = 2.0 * _gas_constant() * _cold_gas(_LEVEL)[0]
    return brentq(lambda film: _radiated(film) + gas * (film - _COLD) - _RESTING['isolated'] * _PHOTON_FLUX, _COLD, 1.0,
                  xtol=1e-14)


def _radiated(film) -> float:
    return _CONTACT * (film ** 4 - _COLD ** 4) / (4.0 * _COLD ** 3)


def _resting(title, temperature, level, heating, **contact):
    spec = _strip(title, 2, heating, pattern='1')
    physics = spec.physics[0]
    physics.settings = {'temperature': temperature, 'gravity': 0.0, 'filling': 'pressure_ratio',
                        'pressure_ratio': math.exp(level / (_gas_constant() * temperature)), 'target_frequency': 2e6}
    for feature in physics.features:
        if feature.type in ('film_temperature', 'evaporation'):
            feature.params = {}
        elif feature.type == 'substrate_conductance':
            feature.params = {'conductance': _CONTACT, **contact}
    return spec


def _rest_specs():
    given = {'fed': _HEAT, 'isolated': {**_HEAT, 'helium_supply': 'gas'}, 'solid': {**_SOLID, 'helium_supply': 'gas'},
             'held': _HEAT}
    specs = {name: _resting(f'film at rest in steady light, {name}', _COLD, _LEVEL,
                            {**heating, 'steady_photons': _RESTING[name]},
                            temperature_law='cubic' if name == 'isolated' else 'constant')
             for name, heating in given.items()}
    held = specs['held'].physics[0]
    held.settings = {**held.settings, 'filling': 'mean_thickness', 'mean_thickness': 12e-9}
    held.features = [feature for feature in held.features if feature.type != 'evaporation']
    film = _isolated_film()
    specs['typed'] = _resting('the same film, its temperature typed', film, _isolated_level(film) + _fountain(film),
                              _HEAT, conductance=_CONTACT * (film / _COLD) ** 3)
    return specs


def _check_rest(results_by_name):
    checks, tables = SubChecks(), {name: results.result(_PHYSICS, 'g0') for name, results in results_by_name.items()}
    rate, steepness = _cold_gas(_LEVEL)
    for name, photons in _RESTING.items():
        film, warmer = tables[name]['film_temperature'], tables[name]['film_temperature'] / _COLD
        if name == 'held':
            level, emitted = _LEVEL, rate
        elif name == 'fed':
            level, emitted = _LEVEL + _fountain(film), rate * warmer ** 2 * math.exp(steepness * (1.0 - 1.0 / warmer))
        else:
            level, emitted = _isolated_level(film) + _fountain(film), rate
        thickness = float(results_by_name[name].session.physics[_PHYSICS].profile.thickness.mean())
        checks.add_relative(f'{name}_thickness', thickness, (-_ALPHA / level) ** (1.0 / 3.0), 1e-6)
        carried = 0.0 if name == 'held' else _gas_constant() * (
            2.0 * (film * emitted - _COLD * rate) + steepness * _COLD * (emitted - rate))
        if name == 'solid':                    # a bath takes the rest of the heat
            solid = tables[name]['solid_temperature_max']
            checks.add_relative('solid_to_film', _CONTACT * (solid - film), carried, 1e-6)
            carried += _SOLID['solid_conductance'] * (solid - _COLD) / (_LENGTH * _ACROSS)
        else:
            carried += _radiated(film) if name == 'isolated' else _CONTACT * (film - _COLD)
        checks.add_relative(f'{name}_heat', carried, photons * _PHOTON_FLUX, 1e-6)
    waves, typed = (dict(zip(tables[name]['columns'], tables[name]['rows'][0])) for name in ('isolated', 'typed'))
    for name in ('frequency', 'mechanical_quality', 'heating_per_photon'):
        checks.add_relative(name, waves[name], typed[name], 1e-5)
    return checks.result()


# ---- superfluid_film_light_in_time: 0.8 K, laser above the resonance
_COOL, _STEPS, _PERIODS = 0.8, 20, 20
_TOUCH, _BRIGHT = 100.0, 0.8                                                 # G_s, n_m / 2: 1.5 x the onset
_IN_TIME = {'surface_share': 0.5, 'surface_heat_to': 'film', 'absorption_rate': _ABSORPTION,
            'solid_heat_capacity': 1e-14, 'solid_conductance': 1e-8}
_RISE = 8                                                                    # periods in which the laser gets bright
_OFF = 2                                                                     # periods with the laser off, 'steady' only
_RUNS = {'small': 1e-16, 'steady': 5e-11}                                    # height of the wave at the start [m]


def _in_light() -> dict:
    """The linear film in the light (header): wave 'omega', 'shift' at rest, photons 'n', detuning 'D', H 'response'."""
    from . import helium_data
    from .light_in_time import steady_shift
    k, liquid = _wavenumber(2), _Liquid(_COOL, *(float(getattr(helium_data, name)(_COOL)) for name in (
        'entropy', 'specific_heat', 'surface_heat_capacity')))
    matrix, area = _matrix(k, _coefficients(conductance=_TOUCH), liquid), _LENGTH * _ACROSS
    source = np.array([-HBAR * _TWO_PI * _SHIFT / (_RHO * area), 0.0, _IN_TIME['surface_share'] * HBAR * _TWO_PI ** 2
                       * _OPTICAL * _ABSORPTION / (area * liquid.capacity)])

    def response(omega):
        return _TWO_PI * _SHIFT * 0.5 * np.linalg.solve(1j * omega * np.eye(3) - matrix, source)[1]
    kappa = _TWO_PI * _LINEWIDTH
    shift = steady_shift(response(0.0).real, 2.0 * _BRIGHT, kappa, _DETUNING * kappa)
    detuning = _DETUNING * kappa - shift
    photons = 2.0 * _BRIGHT / (1.0 + (2.0 * detuning / kappa) ** 2)
    slope = photons * 2.0 * detuning / ((0.5 * kappa) ** 2 + detuning ** 2)
    # 1 = slope H: the light is one more term of the film matrix
    values = -1j * np.linalg.eigvals(matrix + slope * np.outer(source, [0.0, _TWO_PI * _SHIFT * 0.5, 0.0]))
    return {'omega': complex(values[np.argmax(values.real)]), 'shift': shift, 'n': photons, 'D': detuning,
            'response': response}


def _time_specs():
    specs, period = {}, _TWO_PI / _in_light()['omega'].real
    for name, height in _RUNS.items():
        spec = _strip(f'light that lets a {name} wave grow', 2, _IN_TIME)
        film = spec.physics[0]
        by_type = {feature.type: feature for feature in film.features}
        by_type['film_temperature'].params = {}
        by_type['substrate_conductance'].params = {'conductance': _TOUCH}
        film.features = [feature for feature in film.features if feature.type not in ('evaporation', 'loss_table')]
        film.features += [
            FeatureSpec('laser', 'light_drive', params={'photon_number': _BRIGHT, 'detuning': _DETUNING,
                                                        'rise_time': _RISE * period if name == 'small' else 0.0,
                                                        **({} if name == 'small' else {
                                                            'switch_off': _PERIODS * period, 'fall_time': period})}),
            FeatureSpec('start', 'initial_mode', params={'amplitude': height})]
        film.settings.update(temperature=_COOL, target_frequency=1.0 / period, time_step=period / _STEPS)
        spec.meshes[0].dx = _LENGTH / 20
        spec.study = StudySpec(type=TIME_DEPENDENT_STUDY, settings={
            'duration': (_PERIODS + (0 if name == 'small' else _OFF)) * period, 'n_snapshots': 1})
        specs[name] = spec
    return specs


def _check_time(results_by_name):
    from ...model.quantum_seam import oscillation_in_prompt_light
    checks, linear = SubChecks(), _in_light()
    step, expected = _TWO_PI / linear['omega'].real / _STEPS, linear['omega']
    for name, results in results_by_name.items():
        balances = {record['check']: record['residual'] for record in results.summary()['conservation']['checks']}
        checks.add(f'{name}_balances', set(balances) == {'film_energy_balance', 'film_heat_balance',
                                                         'solid_heat_balance', 'film_volume_balance'}, sorted(balances))
        for check, residual in balances.items():
            checks.add_error(f'{name}_{check}', residual, 1e-8)

    # the growing wave: s[i + 1] + b s[i] + c s[i - 1] = const
    shift = results_by_name['small'].result(_PHYSICS, 'laser')['series']['resonance_shift'][(_RISE + 2) * _STEPS:]
    terms = np.linalg.lstsq(np.column_stack([shift[1:-1], shift[:-2], np.ones(len(shift) - 2)]), shift[2:],
                            rcond=None)[0]
    root = max(np.roots([1.0, -terms[0], -terms[1]]), key=lambda value: value.imag)
    omega = 2.0 / step * np.tan(-0.5j * np.log(root))
    checks.add('grows', omega.imag < 0.0, omega.imag)
    checks.add_error('wave_in_light', abs(omega - expected) / abs(expected.imag), 0.03, found=[omega.real, omega.imag],
                     expected=[expected.real, expected.imag])
    checks.add_relative('growth', omega.imag, expected.imag, 0.005)
    checks.add_relative('steady_shift', terms[2] / (1.0 - terms[0] - terms[1]), linear['shift'] / _TWO_PI, 0.005)

    # the steady swing
    series = results_by_name['steady'].result(_PHYSICS, 'laser')['series']
    amplitude, omega, photons = oscillation_in_prompt_light(
        linear['response'], _TWO_PI * _LINEWIDTH, linear['D'], linear['n'], linear['omega'],
        linear['response'](0.0).real)
    dark = -_OFF * _STEPS                      # samples from switch_off on: half the power after half the fall, then 0
    half = 2.0 * _BRIGHT * 0.5 / (1.0 + (2.0 * (series['resonance_shift'] / _LINEWIDTH - _DETUNING)) ** 2)
    checks.add_relative('switch_off', float(series['photon_number'][dark + _STEPS // 2 - 1]),
                        float(half[dark + _STEPS // 2 - 1]), 1e-9)
    checks.add('dark', not series['photon_number'][dark // 2:].any(), series['photon_number'][dark // 2:].max())
    series = {name: values[:dark] for name, values in series.items()}
    last = slice(-round(6 * _TWO_PI / omega / step), None)
    checks.add_relative('swing', math.sqrt(2.0) * float(np.std(series['resonance_shift'][last])),
                        amplitude / _TWO_PI, 0.015)
    checks.add_relative('mean_photons', float(series['photon_number'][last].mean()), photons, 0.005)
    checks.add_relative('solid_heating', float(series['solid_heating'][last].mean()), float(
        series['absorbed_power'][last].mean()) / _IN_TIME['solid_conductance'], 0.01)
    return checks.result()


LIGHT_HEATING_CASES = (
    SelfTestCase(
        'superfluid_film_light_heating', 'Superfluid film: heat of the absorbed light (1D)',
        'Typed light 1 + cos(2 pi x / L) on a strip that heats the film: force of the heat on the wave against '
        'radiation pressure, steady heating per photon, and the loop light -> heat -> film -> light at driven '
        'frequencies, all against the 3 x 3 matrix of the plane wave. A solid of one temperature under half of the '
        'film, also of a disk with a vortex at rest under steady_photons: the force in the table is that of the '
        'driven response, and heat and flow each shape the film at rest once. absorption_rate 0 leaves every older '
        'column of the table bit for bit.',
        _specs, _check, backends=('cpu',)),
    SelfTestCase(
        'superfluid_film_steady_light', 'Superfluid film: at rest under the steady heat of light (1D)',
        'Even light warms a strip of film (steady_photons): thickness and heat balance of a film that is fed along '
        'itself, which gets thicker, of an isolated one over a conductance that grows as T^3, which dries until no more '
        'evaporates than condenses, of one on a solid of one temperature, and of a held amount of helium that does not '
        'evaporate, against closed forms. Frequency and quality factor of the waves are those of a '
        'film whose temperature and gas pressure are typed.',
        _rest_specs, _check_rest, backends=('cpu',)),
    SelfTestCase(
        'superfluid_film_light_in_time', 'Superfluid film: a wave that light lets grow (1D, in time)',
        'Typed light 1 + cos(2 pi x / L) warms a strip at 0.8 K and the solid under it, laser half a linewidth above '
        'the resonance. A small wave: frequency, growth rate and steady shift against the plane wave with the light as '
        'one more term, at the frequency that the midpoint rule gives. A high wave: steady swing and mean photon '
        'number against the balance of one oscillation (quantum.oscillation, light without delay). '
        'Balances of energy and of heat in film and solid.',
        _time_specs, _check_time, backends=('cpu',)),
)
