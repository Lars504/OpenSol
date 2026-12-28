"""Checks of quantum.photothermal (pure numbers): no heat gives OptomechanicalSystem; damping, spring and occupation of
one wave against the closed forms, a loop equation in exp(+j omega t) and the commutators; two close waves; the steady
amplitude against the nonlinear equations in time; running waves in counter-propagating light; refusals."""
import math

import numpy as np

from .selftests import _close, _raises, _small

_TWO_PI = 2.0 * math.pi
_KAPPA = 100e6                                                            # Hz
_HEAT = (900.0, 300.0)
_ROUND_OFF, _SOLVES, _WEAK, _TIME = 1e-12, 1e-8, 1e-2, 2e-2


def _channels(kappa=_KAPPA):
    from .gaussian import DecayChannel
    return [DecayChannel('port', 0.5 * kappa), DecayChannel('absorption', 0.05 * kappa, 'absorption'),
            DecayChannel('rest', 0.45 * kappa, 'radiation')]


def _wave(name='wave', frequency=183e3, quality=700.0, g0=2.5e3):
    from .optomechanics import MechanicalMode
    return MechanicalMode(name, frequency, quality, g0, 0.5, zero_point_motion=1e-15)


def check_quantum_photothermal(add):
    """Every check of the module docstring."""
    from .photothermal import PhotothermalSystem
    _check_no_heat(add)
    _check_one_wave(add)
    _check_loop(add)
    _check_oscillation(add)
    _check_running(add)
    _raises(add, 'heat_without_absorption_refused',
            lambda: PhotothermalSystem(_channels()[:1], [_wave()], {'wave': _HEAT}, 1.0, 0.0))
    _raises(add, 'unknown_wave_refused', lambda: PhotothermalSystem(_channels(), [_wave()], {'other': _HEAT}, 1.0, 0.0))


def _check_no_heat(add):
    from .optomechanics import Drive, OptomechanicalSystem
    from .photothermal import PhotothermalSystem
    waves = [_wave(), _wave('second', 260e3, 500.0, 1e3)]
    system = OptomechanicalSystem(1.9e14, _channels(), waves, Drive('port', 1e-9, -0.5 * _KAPPA))
    plain = system.mode_results('wave')
    heated = PhotothermalSystem(_channels(), waves, {}, system.n_cav, -0.5 * _KAPPA).mode_results('wave')
    for key in ('g', 'optical_damping', 'optical_spring', 'occupation', 'occupation_weak', 'occupation_thermal',
                'backaction_occupation_weak'):
        _close(add, f'no_heat_{key}', heated[key], plain[key], _SOLVES)
    _small(add, 'no_heat_adds_nothing', abs(heated['heat_damping']) + abs(heated['absorption_noise_occupation']), 0.0)


def _check_one_wave(add):
    """Weak light, both signs of the heat: the side that cools changes with it."""
    from .photothermal import PhotothermalSystem, heat_number, signed_onset_photon_number
    wave = _wave()
    for name, heat, side in (('late', _HEAT, -0.5), ('early', (-900.0, -300.0), 0.5)):
        system = PhotothermalSystem(_channels(), [wave], {'wave': heat}, 0.5, side * _KAPPA)
        result = system.mode_results('wave')
        _close(add, f'{name}_damping', result['optical_damping_exact'], result['optical_damping'], _WEAK)
        _close(add, f'{name}_spring', result['optical_spring_exact'], result['optical_spring'], _WEAK)
        _close(add, f'{name}_occupation', result['occupation'], result['occupation_weak'], _WEAK)
        damped = wave.gamma + _TWO_PI * result['optical_damping_exact']
        noise = system.couplings['wave'] ** 2 * abs(system.zeta['wave']) ** 2 / system.kappa_absorption
        _close(add, f'{name}_absorption_noise', result['absorption_noise_occupation'], noise / damped, _WEAK)
        _small(add, f'{name}_commutators', system.commutator_residual(), _ROUND_OFF)
        add(f'{name}_cools', result['optical_damping_exact'] > 0.0 and result['heat_damping'] > 0.0)
    onset = signed_onset_photon_number(wave.g0_angular, _TWO_PI * _KAPPA, wave.omega, wave.gamma, heat_number(*_HEAT))
    states = [PhotothermalSystem(_channels(), [wave], {'wave': _HEAT}, factor * onset, 0.5 * _KAPPA).growing
              for factor in (0.98, 1.02)]
    add('onset_bracketed', onset > 0.0 and states == [(), ('wave',)], value=str(states))


def _check_loop(add):
    """Eigenvalues of two close waves in strong light: 1 = n chi(omega) H(omega) in exp(+j omega t)."""
    from .photothermal import PhotothermalSystem, heat_number, light_response, vibration_response
    waves = [_wave(), _wave('second', 184e3, 600.0, 1.5e3)]
    heat = {'wave': _HEAT, 'second': (-300.0, 200.0)}
    system = PhotothermalSystem(_channels(), waves, heat, 100.0, -0.5 * _KAPPA)
    response = vibration_response(waves, [heat_number(*heat[wave.name]) for wave in waves])
    for name, value in system.eigenvalues.items():
        loop = system.photons * light_response(-1j * value, system.kappa, system.delta) * response(-1j * value)
        _close(add, f'loop_{name}', [loop.real, 1.0 + loop.imag], [1.0, 1.0], _SOLVES)
    _small(add, 'loop_uncertainty', max(0.0, -system.uncertainty_margin()), _SOLVES)


def _check_oscillation(add):
    """Steady amplitude of a wave of low Q beyond its onset against the equations of motion (Runge-Kutta)."""
    from .photothermal import PhotothermalSystem, heat_filter, onset_photon_number
    kappa, wave, heat, detuning, photons = _TWO_PI * 3e6, _wave('wave', 1e6, 20.0, 2e4), (10.0, 6.0), 1e6, 20.0
    system = PhotothermalSystem(_channels(3e6), [wave], {'wave': heat}, photons, detuning)
    static = -2.0 * wave.g0_angular ** 2 / wave.omega * (1.0 + sum(heat))              # of the filter at rest
    found = system.oscillation(static)
    direct, late = heat_filter(system.zeta['wave'])
    push = -2.0 * wave.g0_angular ** 2                    # of the shift of the resonance per photon

    def rates(state):
        field, shift, speed, filtered = state
        change = abs(field) ** 2 - photons
        return np.array([(1j * (system.delta - shift.real) - 0.5 * kappa) * field + drive, speed,
                         -wave.omega ** 2 * shift - wave.gamma * speed
                         + push * wave.omega * ((1.0 + direct) * change + late * filtered),
                         wave.omega * (change - filtered)])
    drive = math.sqrt(photons) * complex(0.5 * kappa, -system.delta)
    state = np.array([math.sqrt(photons), 0.8 * found.amplitude, 0.0, 0.0], dtype=np.complex128)
    step, periods = _TWO_PI / wave.omega / 60, 40
    shifts = np.empty(60 * periods)
    for index in range(shifts.size):
        first = rates(state)
        second = rates(state + 0.5 * step * first)
        third = rates(state + 0.5 * step * second)
        state = state + step / 6.0 * (first + 2.0 * second + 2.0 * third + rates(state + step * third))
        shifts[index] = state[1].real
    swing = np.ptp(shifts[-120:]) / 2.0
    _close(add, 'oscillation_amplitude', found.amplitude, swing, _TIME, onset=onset_photon_number(
        wave.g0_angular, kappa, system.delta, wave.omega, wave.gamma, system.zeta['wave']))


def _check_running(add):
    """Growth of the waves with and against the light with heat against heat_gain; the noise keeps the commutators."""
    from .counter_propagating import CounterPropagatingLight, RunningWave
    from .photothermal import heat_gain
    waves = [RunningWave('with', 5.3e6, 3e3, 200.0, 0.3, True, 3.0, -2.0),
             RunningWave('against', 5.2e6, 4e3, 160.0, 0.3, False, 2.0, 2.5)]
    channels = _channels(4e6)
    light = CounterPropagatingLight(1.9e14, channels, waves, 'port', 1e-10, 1e6)
    for wave in waves:
        numbers = light.wave_numbers(wave.name)
        gain = heat_gain(wave.rate_angular, light.photon_numbers[0], light.kappa, light.delta, wave.omega, wave.zeta,
                         wave.with_light)
        _close(add, f'running_{wave.name}_damping', _TWO_PI * numbers['optical_damping'], -gain, _WEAK)
    _small(add, 'running_commutators', max(light.system.commutator_residual(),
                                           light.model.output_commutator_error([5e6, -5e6])), 1e-9)
    _raises(add, 'running_heat_from_both_sides_refused', lambda: CounterPropagatingLight(
        1.9e14, channels, waves, 'port', 1e-10, 1e6, backward_power=1e-10))
