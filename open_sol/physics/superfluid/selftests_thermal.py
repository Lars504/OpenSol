"""Self-tests of the film temperature (thermal): standing waves of a strip against the 3 x 3 dispersion matrix with each
loss alone and all together, their limits, the loss budget, the balances of a film driven by heat, and the features."""
# A strip of length L with free ends: eta, phi, theta ~ cos(k x), k = n pi / L; the plane wave of the thermal header with
# d/dt (phi, eta, theta) = matrix @ (phi, eta, theta), omega = -j x eigenvalue. The constants are typed: near those of
# helium at 1.2 K, the conductance and the conductivity made up for the test, no data.
import math
import warnings
from typing import NamedTuple

import numpy as np

from ...model.schema import EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, no_runs
from ...model.spec import DomainSpec, FeatureSpec, GeometrySpec, MeshSpec, ModelSpec, PhysicsSpec, StudySpec

_PHYSICS, _LENGTH, _CELLS = 'film', 10e-6, 40
_RHO, _SIGMA, _FRACTION, _ALPHA, _THICKNESS = 145.0, 3.5e-4, 0.9, 2.6e-24, 10e-9
_TEMPERATURE, _ENTROPY, _SPECIFIC_HEAT = 1.2, 50.0, 300.0
_LATENT, _PRESSURE, _ACCOMMODATION = 2.1e4, 80.0, 0.8
_CONDUCTANCE, _CONDUCTIVITY = 300.0, 0.1          # about omega x heat capacity per area, the largest loss
_POTENTIAL = -_ALPHA / _THICKNESS ** 3            # mu_0 of the uniform film
_GAS = 1.380649e-23 / 6.64647908e-27              # k_B / m4 [J/(kg K)]
_FLOW = _FRACTION * _RHO * _THICKNESS             # rho_s d
_CAPACITY = _RHO * _THICKNESS * _SPECIFIC_HEAT
_TOLERANCE = 2e-6                                 # quadratic cells: (k h)^4 / 1440 = 4e-7 at n = 2


class _Liquid(NamedTuple):
    temperature: float
    entropy: float
    specific_heat: float
    surface: float = 0.0                          # heat capacity per area of the surface

    @property
    def capacity(self) -> float:
        return _RHO * _THICKNESS * self.specific_heat + self.surface


_WARM = _Liquid(_TEMPERATURE, _ENTROPY, _SPECIFIC_HEAT)


def _coefficients(evaporation=0.0, conductance=0.0, conductivity=0.0) -> dict:
    """evaporation: factor on the vapour pressure (0: none)."""
    thermal = _GAS * _TEMPERATURE
    collisions = (_ACCOMMODATION * evaporation * _PRESSURE * math.exp(_POTENTIAL / thermal)
                  / math.sqrt(2.0 * math.pi * thermal))
    return {'mobility': collisions / thermal, 'heat': _LATENT - _POTENTIAL - 0.5 * thermal, 'gas': 2.0 * collisions * _GAS,
            'conductance': conductance, 'conductivity': conductivity}


_LOSSES = {'adiabatic': {}, 'conductance': {'conductance': _CONDUCTANCE}, 'evaporation': {'evaporation': 1.0},
           'all': {'evaporation': 1.0, 'conductance': _CONDUCTANCE, 'conductivity': _CONDUCTIVITY}}


def _wavenumber(number) -> float:
    return number * math.pi / _LENGTH


def _force(k) -> float:
    """F = f + sigma k^2 / rho [m/s^2]."""
    return 3.0 * _ALPHA / _THICKNESS ** 4 + _SIGMA * k ** 2 / _RHO


def _matrix(k, coefficients, liquid=_WARM) -> np.ndarray:
    """d/dt (phi, eta, theta) of the plane wave."""
    temperature, entropy, capacity = liquid.temperature, liquid.entropy, liquid.capacity
    force, flow = _force(k), _FLOW * k ** 2
    mobility, heat = coefficients['mobility'], coefficients['heat']
    leak = coefficients['gas'] + coefficients['conductance'] + coefficients['conductivity'] * _THICKNESS * k ** 2
    evaporated = mobility * np.array([0.0, force, heat / temperature])                        # J
    return np.array([[0.0, -force, entropy], (np.array([flow, 0.0, 0.0]) - evaporated) / _RHO,
                     (np.array([-temperature * entropy * flow, 0.0, -leak]) - heat * evaporated) / capacity])


def _wave(k, coefficients, liquid=_WARM) -> tuple:
    """(omega, (phi, eta, theta)) of the wave with Re omega > 0."""
    values, vectors = np.linalg.eig(_matrix(k, coefficients, liquid))
    omega = -1j * values
    wave = int(np.argmax(omega.real))
    return complex(omega[wave]), vectors[:, wave]


def _budget(k, coefficients, liquid=_WARM) -> dict:
    """Quality factors of thermal.mode_losses from the plane wave."""
    omega, (phi, eta, theta) = _wave(k, coefficients, liquid)
    evaporated = _force(k) * eta + coefficients['heat'] * theta / _TEMPERATURE                # J / K
    warm = abs(theta) ** 2 / _TEMPERATURE
    powers = {'evaporation': coefficients['mobility'] * abs(evaporated) ** 2, 'gas_conduction': coefficients['gas'] * warm,
              'substrate': np.real(coefficients['conductance']) * warm,
              'film_conduction': coefficients['conductivity'] * _THICKNESS * k ** 2 * warm}
    stored = _FLOW * k ** 2 * abs(phi) ** 2 + _RHO * _force(k) * abs(eta) ** 2 + liquid.capacity * warm
    return {'q_total': omega.real / (2.0 * omega.imag),
            **{f'q_{name}': omega.real * stored / (2.0 * power) for name, power in powers.items()},
            'thermal_share': liquid.capacity * warm / stored, 'temperature_per_thickness': abs(theta / eta)}


# ---- superfluid_film_temperature_waves (no runs) ----
def _heated_film(evaporation=0.0, conductance=0.0, conductivity=0.0, liquid=_WARM, space=None):
    """(LinearFilm of the strip or another space, its FilmHeat)."""
    from .laws import VanDerWaals
    from .linear import film_about
    from .space_curve import line_film_space
    from .thermal import FilmHeat, vapour_exchange
    space = line_film_space(np.linspace(0.0, _LENGTH, _CELLS + 1)) if space is None else space
    film = film_about(space, _THICKNESS, VanDerWaals(_ALPHA),
                      density=_RHO, superfluid_density=_FRACTION * _RHO, surface_tension=_SIGMA)
    exchange = (vapour_exchange(_TEMPERATURE, _LATENT, evaporation * _PRESSURE, _ACCOMMODATION, _POTENTIAL)
                if evaporation else None)
    return film, FilmHeat(film, liquid.temperature, entropy=liquid.entropy, specific_heat=liquid.specific_heat,
                          conductivity=conductivity, conductance=conductance, exchange=exchange)


def _mode(film, omega):
    """The mode nearest omega."""
    from .modes import solve_film_modes
    return solve_film_modes(film, omega.real / (2.0 * math.pi), 1).modes[0]


def _check_waves(results_by_name):
    from .linear import DrivenFilm
    from .modes import solve_film_modes
    from .thermal import FilmHeat, mode_losses, vapour_exchange
    checks = SubChecks()
    for name, losses in _LOSSES.items():
        film, heat = _heated_film(**losses)
        for number in (1, 2):
            k = _wavenumber(number)
            expected, _ = _wave(k, _coefficients(**losses))
            mode = _mode(film, expected)
            checks.add_error(f'{name}_{number}', abs(mode.omega / expected - 1.0), _TOLERANCE,
                             found=[mode.omega.real, mode.omega.imag], expected=[expected.real, expected.imag])
            fields = mode.eta, mode.phi_amplitude, mode.extra['temperature']
            power, energy = sum(heat.losses(*fields).values()), sum(heat.energy(*fields))
            if name == 'adiabatic':
                checks.add_error(f'{name}_{number}_loss', abs(mode.omega.imag / mode.omega.real), 1e-10)
                continue
            checks.add(f'{name}_{number}_decays', mode.omega.imag > 0.0, mode.omega.imag)
            checks.add_relative(f'{name}_{number}_loss_sum', power, 2.0 * mode.omega.imag * energy, 1e-6)
            found, wanted = mode_losses(heat, mode), _budget(k, _coefficients(**losses)) if name == 'all' else {}
            checks.add(f'{name}_{number}_no_other_loss', math.isinf(found['q_other']), found['q_other'])
            for key, value in wanted.items():
                checks.add_relative(f'{name}_{number}_{key}', found[key], value, 1e-4)

    # limits: (losses, closed omega, tolerance)
    k, isothermal = _wavenumber(1), _FRACTION * _THICKNESS * _wavenumber(1) ** 2 * _force(_wavenumber(1))
    adiabatic = isothermal + _FRACTION * k ** 2 * _TEMPERATURE * _ENTROPY ** 2 / _SPECIFIC_HEAT
    # the gas conducts in proportion to the evaporation: its share 2 (R T0 / L*)^2 (3 %) of L*^2 K / T0 stays at any rate
    heat = _coefficients()['heat']
    gas = 2.0 * (_GAS * _TEMPERATURE / heat) ** 2
    fast = isothermal * (1.0 + _TEMPERATURE * _ENTROPY / (heat * (1.0 + gas))) ** 2
    for name, losses, squared, tolerance in (('isothermal_limit', {'conductance': 1e9}, isothermal, _TOLERANCE),
                                             ('adiabatic_limit', {'conductance': 1e-4}, adiabatic, _TOLERANCE),
                                             ('fast_evaporation_limit', {'evaporation': 150.0}, fast, 2e-5)):
        omega = math.sqrt(squared)
        checks.add_relative(name, _mode(_heated_film(**losses)[0], complex(omega)).omega.real, omega, tolerance)

    # heat 1 + cos(k x) [W/m^2] at 0.9 omega_1: mass, heat and work balance over the whole film
    film, heat = _heated_film(**_LOSSES['all'])
    omega = 0.9 * _wave(k, _coefficients(**_LOSSES['all']))[0].real
    load = film.space.load(1.0 + np.cos(k * film.space.points[..., 0]))
    driven = DrivenFilm(film)
    response = driven.solve(omega, {'temperature': load})
    driven.release()
    fields = response.eta, response.phi_amplitude, response.extra['temperature']
    gained = 1j * omega * _RHO * (film.space.load(1.0) @ response.eta)
    lost = heat.evaporation_load(*fields).sum()
    checks.add_error('driven_mass', abs(gained + lost) / abs(lost), 1e-8)
    warmed = 1j * omega * (heat.capacity @ fields[2]).sum() + heat.heat_loss_load(*fields).sum()
    checks.add_error('driven_heat', abs(warmed / load.sum() - 1.0), 1e-8)
    checks.add_relative('driven_work', 0.5 * np.vdot(fields[2], load).real / _TEMPERATURE,
                        sum(heat.losses(*fields).values()), 1e-8)

    _check_cold(checks)
    checks.add_raises('target_zero', lambda: solve_film_modes(_heated_film()[0], 0.0, 1))
    checks.add_raises('no_temperature', lambda: FilmHeat(film, 0.0, entropy=1.0, specific_heat=1.0))
    checks.add_raises('accommodation', lambda: vapour_exchange(1.0, _LATENT, 1.0, 1.5))
    return checks.result()


# Cold helium (0.3 K): almost no entropy, so the temperature of every dof decays at nearly the same rate G / (rho d c),
# 81 relaxations of the strip within 0.2 %. In units of omega_1 they lie 2.55 from the target omega_1, waves 1, 2, 3 at
# 0, 1, 2 (in front of them), wave 4 at 3: a search for 5 waves says that the relaxations are in the way.
_COLD = _Liquid(0.3, 0.184, 0.543)
_COLD_RATE = 2.35                                 # G / (rho d c) over omega_1
_SQUARE_CELLS = 8
# (waves asked for, operator applications allowed: 2 to 3 x what was measured; thousands when a cluster is searched)
_STRIP_SEARCHES, _SQUARE_SEARCHES = ((1, 250), (2, 300), (3, 300), (5, 4000)), ((1, 250), (3, 300))


def _square_space():
    """Planar film of side _LENGTH on _SQUARE_CELLS^2 squares cut in half: x and y waves of one frequency."""
    from ...fem.selftests_harmonic import _rectangle_mesh
    from .space import planar_film_space
    edges = np.linspace(0.0, _LENGTH, _SQUARE_CELLS + 1)
    return planar_film_space(_rectangle_mesh(edges, edges))


def _check_cold(checks) -> None:
    from .modes import solve_film_modes
    first = _wavenumber(1)
    slowest = _wave(first, _coefficients(), _COLD)[0].real
    losses = {'conductance': _COLD_RATE * slowest * _RHO * _THICKNESS * _COLD.specific_heat}
    for shape, space, cells, sizes, searches in (
            ('strip', None, _CELLS, np.arange(1.0, 6.0), _STRIP_SEARCHES),
            ('square', _square_space(), _SQUARE_CELLS, np.sqrt([1.0, 1.0, 2.0]), _SQUARE_SEARCHES)):
        film, _ = _heated_film(liquid=_COLD, space=space, **losses)
        waves = np.array([_wave(size * first, _coefficients(**losses), _COLD)[0] for size in sizes])
        for count, allowed in searches:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', RuntimeWarning)
                found = solve_film_modes(film, slowest / (2.0 * math.pi), count)
            omegas, name = np.array([mode.omega for mode in found.modes]), f'cold_{shape}_{count}'
            behind = bool(abs(waves[count - 1] - slowest) > slowest * math.hypot(1.0, _COLD_RATE))
            checks.add(f'{name}_complete', found.converged and found.crowded == behind and len(caught) == int(behind),
                       [str(entry.message) for entry in caught])
            checks.add_bound(f'{name}_applications', found.operator_applications, allowed)
            tolerance = max(_TOLERANCE, 2.0 * (sizes[count - 1] * math.pi / cells) ** 4 / 1440.0)
            checks.add_error(f'{name}_waves', float(np.abs(omegas / waves[:count] - 1.0).max()) if len(omegas) == count
                             else math.inf, tolerance)
            checks.add_relative(f'{name}_quality', omegas[0].real / (2.0 * omegas[0].imag),
                                waves[0].real / (2.0 * waves[0].imag), 5.0 * tolerance)


# ---- superfluid_film_temperature_model: the features: wave 1 with every loss, and the strip under heat q cos(k x)
_FLUX, _ABSORBED, _SHIFTS = 1e-3, 0.5, (0.5, 1.0, 1.5)
# On resonance a frequency error e changes the power by about 1300 e: Q = 149, and the part of theta in phase with the heat
# is 0.22 of it. e = (k h)^4 / 1440 gives 3.5e-5 with 40 cells, 2.2e-6 with 80; the float32 cell width adds 3e-6.
_MODEL_CELLS = 80
# a solid that warms with wave 1 about as much as the boundary lets through: K k = 0.3 kW/(m^2 K), omega C / K = 1.0 k^2
_SOLID = {'conductivity': 1e-3, 'density': 2400.0, 'specific_heat': 0.05}
_LITTLE_GAS = 0.02                                # x the vapour pressure: the solid then takes most of the heat
_OFF_TARGET = 0.7                                 # of the wave: |G_eff| at the target is about 10 % off


def _on_solid(omega) -> dict:
    """_coefficients with all losses at omega: the boundary in series with a half space whose temperature goes as exp(-q
    z), q^2 = k_f^2 + j omega C / K, k_f of the isothermal wave: Re omega^2 = r d k_f^2 (f + sigma k_f^2 / rho)."""
    stiffness, tension = 3.0 * _ALPHA / _THICKNESS ** 4, _SIGMA / _RHO
    drive = np.real(omega) ** 2 / (_FRACTION * _THICKNESS)
    along = (math.sqrt(stiffness ** 2 + 4.0 * tension * drive) - stiffness) / (2.0 * tension)      # k_f^2
    conductivity, capacity = _SOLID['conductivity'], _SOLID['density'] * _SOLID['specific_heat']
    solid = conductivity * np.sqrt(along + 1j * omega * capacity / conductivity)
    return _coefficients(evaporation=_LITTLE_GAS, conductivity=_CONDUCTIVITY,
                         conductance=1.0 / (1.0 / _CONDUCTANCE + 1.0 / solid))


def _wave_on_solid(k) -> complex:
    """omega of the wave that meets G_eff at its own omega."""
    omega = _wave(k, _coefficients())[0]
    for _ in range(40):
        omega = _wave(k, _on_solid(omega))[0]
    return omega


def _tabled() -> _Liquid:
    """The typed entropy with the heat capacities of an empty specific_heat, 1/10 of it that of the surface."""
    from .helium_data import specific_heat, surface_heat_capacity
    return _Liquid(_TEMPERATURE, _ENTROPY, float(specific_heat(_TEMPERATURE)), float(surface_heat_capacity(_TEMPERATURE)))


def _model_spec(title, features, study, target=0.0, gas=1.0, film_heat=_SPECIFIC_HEAT, **solid):
    settings = {'helium_properties': 'typed', 'helium_density': _RHO, 'helium_surface_tension': _SIGMA,
                'superfluid_fraction': _FRACTION, 'temperature': _TEMPERATURE, 'gravity': 0.0,
                'mean_thickness': _THICKNESS, 'target_frequency': target}
    common = [FeatureSpec('coating', 'film', ['all'], {'alpha_vdw': _ALPHA}),
              FeatureSpec('warmth', 'film_temperature', [], {'entropy': _ENTROPY, 'specific_heat': film_heat,
                                                             'thermal_conductivity': _CONDUCTIVITY}),
              FeatureSpec('gas', 'evaporation', [], {'latent_heat': _LATENT, 'vapour_pressure': gas * _PRESSURE,
                                                     'accommodation_coefficient': _ACCOMMODATION}),
              FeatureSpec('contact', 'substrate_conductance', ['all'], {'conductance': _CONDUCTANCE, **solid}),
              FeatureSpec('losses', 'loss_table')]
    return ModelSpec(
        title=f'Self-test: {title}', domain=DomainSpec(size_x=_LENGTH, size_y=None),
        geometry=[GeometrySpec('quarter', 'point', {'x': 0.25 * _LENGTH, 'y': 0.0})],
        physics=[PhysicsSpec(_PHYSICS, 'superfluid_film', settings=settings, features=[*common, *features])],
        meshes=[MeshSpec(mode='uniform', dx=_LENGTH / _MODEL_CELLS)], solver_defaults=cpu_defaults(), study=study)


def _model_specs():
    k = _wavenumber(1)
    frequency, tabled = (_wave(k, _coefficients(**_LOSSES['all']), liquid)[0].real / (2.0 * math.pi)
                         for liquid in (_WARM, _tabled()))
    heated = [FeatureSpec('light', 'heat_drive', ['all'], {'heat_flux': f'{_FLUX!r} * cos({k!r} * x)',
                                                           'absorbed_fraction': _ABSORBED}),
              FeatureSpec('warm', 'film_temperature_probe', ['quarter']),
              FeatureSpec('moved', 'film_probe', ['quarter'])]
    modes = StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 1})
    sweep = StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings={'frequencies': [frequency * shift for shift in _SHIFTS]})
    return {'modes': _model_spec('film temperature: damped wave', [], modes, tabled, film_heat=None),
            'driven': _model_spec('film temperature: heated strip', heated, sweep),
            'modes_on_solid': _model_spec('film temperature: wave that warms the solid', [], modes,
                                          _OFF_TARGET * _wave_on_solid(k).real / (2.0 * math.pi), _LITTLE_GAS,
                                          **_SOLID),
            'driven_on_solid': _model_spec('film temperature: heated strip on a solid that warms', heated, sweep,
                                           gas=_LITTLE_GAS, **_SOLID)}


def _check_model(results_by_name):
    checks, k = SubChecks(), _wavenumber(1)
    held, on_solid, tabled = _coefficients(**_LOSSES['all']), _wave_on_solid(k), _tabled()
    for suffix, omega, coefficients_at, liquid in (('', _wave(k, held, tabled)[0], lambda omega: held, tabled),
                                                   ('_on_solid', on_solid, _on_solid, _WARM)):
        table = results_by_name[f'modes{suffix}'].result(_PHYSICS, 'losses')
        row = dict(zip(table['columns'], table['rows'][0]))
        checks.add_relative(f'frequency{suffix}', row['frequency'], omega.real / (2.0 * math.pi), _TOLERANCE)
        for name, value in _budget(k, coefficients_at(omega), liquid).items():
            checks.add_relative(f'{name}{suffix}', row[name], value, 1e-4)
        checks.add_error(f'surface_share{suffix}', abs(row['surface_heat_share'] - liquid.surface / liquid.capacity), 1e-6)
        checks.add(f'no_other_loss{suffix}', math.isinf(row['q_other']), row['q_other'])
        _check_driven(checks, results_by_name[f'driven{suffix}'], suffix, k, coefficients_at)
    stiff = _wave(k, _coefficients(evaporation=_LITTLE_GAS, conductance=_CONDUCTANCE, conductivity=_CONDUCTIVITY))[0]
    at_target = _wave(k, _on_solid(_OFF_TARGET * on_solid.real))[0]
    checks.add('solid_matters', abs(on_solid.imag / stiff.imag - 1.0) > 0.05
               and abs(on_solid.imag / at_target.imag - 1.0) > 0.005, [on_solid.imag, stiff.imag, at_target.imag])
    return checks.result()


def _check_driven(checks, driven, suffix, k, coefficients_at) -> None:
    point = math.cos(0.25 * math.pi)
    warm, moved = driven.result(_PHYSICS, 'warm'), driven.result(_PHYSICS, 'moved')
    omegas = 2.0 * math.pi * np.asarray(warm['x'], dtype=np.float64)
    source = np.array([0.0, 0.0, _ABSORBED * _FLUX / _CAPACITY])
    waves = np.array([np.linalg.solve(1j * omega * np.eye(3) - _matrix(k, coefficients_at(omega)), source)
                      for omega in omegas])
    checks.add(f'points{suffix}', len(omegas) == len(_SHIFTS), len(omegas))
    for result, component, expected in ((warm, 'temperature', waves[:, 2]), (moved, 'eta', waves[:, 1])):
        found = np.asarray(result['series'][f'{component}_re']) + 1j * np.asarray(result['series'][f'{component}_im'])
        checks.add_error(f'driven_{component}{suffix}',
                         float(np.abs(found - point * expected).max() / np.abs(expected).max()), 1e-5)
    table = driven.result(_PHYSICS, 'losses')
    powers = sorted((row[0], sum(value for name, value in zip(table['columns'], row) if name.startswith('power_')))
                    for row in table['rows'])
    work = 0.25 * _LENGTH * _ABSORBED * _FLUX * waves[:, 2].real / _TEMPERATURE            # per metre across
    powers = np.array([power for _, power in powers])
    checks.add_error(f'driven_power{suffix}', float(np.abs(powers / work - 1.0).max()), 1e-5)


THERMAL_FILM_CASES = (
    SelfTestCase(
        'superfluid_film_temperature_waves', 'Superfluid film: waves with temperature and evaporation (1D)',
        'Waves 1 and 2 of a 10 um strip against the 3 x 3 dispersion matrix without exchange, with a substrate conductance '
        f'alone, with evaporation alone and with all losses, complex frequency to {_TOLERANCE:g}: no loss at first, '
        'decay in the others, and the decay equal to the sum of the losses by channel; isothermal, adiabatic and '
        'fast-evaporation limits; balance of mass, heat and work of a strip driven by heat; refusals. Cold helium, '
        'whose relaxations all have one rate, on a strip and a square: the search converges in few steps, finds every '
        'wave (also the x / y pair) with its quality factor, and says when relaxations are nearer than waves wanted.',
        no_runs, _check_waves),
    SelfTestCase(
        'superfluid_film_temperature_model', 'Superfluid film: features of the film temperature (1D)',
        'The model path with film_temperature, evaporation, substrate_conductance and heat_drive: quality factor by channel '
        'in the loss table, temperature and thickness at a point under an oscillating heat flux, and its power, against the '
        'plane wave; the damped wave with the heat capacities of the tables (liquid and surface). The same on a solid that '
        'warms with the wave: the boundary in series with a half space at the complex frequency of the wave, found from a '
        'target 30 % off.',
        _model_specs, _check_model),
)
