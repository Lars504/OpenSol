"""Self-test checks of quantum.transducer (CPU, no model run) against closed forms: the vibration - circuit coupling by
its zero-point charge, by the open / short frequencies and by the circuit equation, the decay into a line, conversion
efficiency and bandwidth, reciprocity and commutators, added noise (thermal, circuit loss, optical sideband) and the
refusals. The SelfTestCase that runs them lives in model.selftests_analytic (quantum imports no model)."""
import math

import numpy as np

from ..core.constants import HBAR, K_B
from .selftests import _OPTICAL_FREQUENCY, _close, _drive_power, _raises, _small

_TWO_PI = 2.0 * math.pi
# Toy numbers [Hz]: a 5 GHz vibration in tune with its circuit, sidebands resolved (kappa / 4 Omega = 5e-5)
_OMEGA = 5e9
_KAPPA_E, _ESCAPE_E = 1e6, 0.7
_KAPPA_O, _ESCAPE_O = 1e6, 0.6
_GAMMA = 1e3
_G_EM, _G_OM = 2e4, 3e4                # C_em = 1.6, C_om = 3.6
_KAPPA_BROAD, _G_BROAD = 2.5e9, 1e6    # sidebands half resolved: A_+ / A_- = 0.0154, C_om = 1.6
# Tolerances (relative, uncalibrated) and why:
_ROUND_OFF = 1e-12     # one formula against another on numbers of O(1)
_ROOTS = 1e-9          # eigenvalues against polynomial roots
_RESONANT = 1e-7       # scattering on a resonance: eps x frequency / half linewidth ~ 1e-10 .. 1e-9
_RESOLVED = 1e-6       # closed peak values: (kappa / 4 Omega)^2 ~ 3e-9, sideband shifts / linewidth squared
_BANDWIDTH = 2e-2      # the filters kappa_e, kappa_o narrow the line by ~ 4 (g_em^2 + g_om^2) / kappa^2 ~ 5e-3
_SIDEBAND = 1e-5       # off-resonant part of the motion: Gamma_total / (4 Omega) ~ 3e-7
_FIRST_ORDER = 1e-3    # line decay to first order: gamma_e / omega ~ 4e-5


def _temperature(occupation):
    """Temperature [K] of a mode of frequency _OMEGA with this occupation."""
    return HBAR * _TWO_PI * _OMEGA / (K_B * math.log1p(1.0 / occupation))


def _optical_channels(linewidth=_KAPPA_O, escape=_ESCAPE_O):
    from .gaussian import DecayChannel
    channels = [DecayChannel('bus', escape * linewidth)]
    if escape < 1.0:
        channels.append(DecayChannel('absorption', (1.0 - escape) * linewidth, 'absorption'))
    return channels


def _transducer(modes, temperature=0.0, channels=None, detuning=-_OMEGA, frequency=_OMEGA):
    from .transducer import MicrowaveResonator, Transducer
    resonator = MicrowaveResonator(frequency, _ESCAPE_E * _KAPPA_E, (1.0 - _ESCAPE_E) * _KAPPA_E, temperature, 0.0)
    return Transducer(resonator, modes, channels or _optical_channels(), detuning, 'bus')


def check_quantum_transducer(add):
    """Every check of the module docstring."""
    _check_circuit(add)
    _check_line(add)
    _check_conversion(add)
    _check_noise(add)
    _check_refusals(add)


def _check_circuit(add):
    """Coupling from the zero-point charge = from the open / short frequencies; two vibrations with one circuit: the
    normal modes of the compiled Hamiltonian solve the circuit equation (this pins g, the loaded frequencies and the
    coupling between the vibrations)."""
    from .measures import symplectic_form
    from .transducer import (MicrowaveResonator, Transducer, TransducerMode, coupling_from_frequencies,
                             electromechanical_coupling)
    short, clamped, total, mass, k_squared = 4e9, 3e-15, 2e-14, 1e-15, 0.1
    motional = clamped * k_squared / (1.0 - k_squared)
    charge = -_TWO_PI * short * math.sqrt(motional * mass)
    direct = electromechanical_coupling(charge, mass, short, total, 4.5e9)
    route = coupling_from_frequencies(short, short / math.sqrt(1.0 - k_squared), clamped, total, 4.5e9)
    _close(add, 'zero_point_charge_vs_open_short', -direct['coupling'], route['coupling'], _ROUND_OFF * 100.0)
    _close(add, 'loaded_frequency', direct['loaded_frequency'], route['loaded_frequency'], _ROUND_OFF)
    _close(add, 'open_short_k_eff', route['k_eff_squared'], k_squared, _ROUND_OFF * 100.0)
    # C_m / C = 0.05 and 0.1, opposite charges: strong coupling, eigenvalues against (w_a^2 - y) (y_1 - y) (y_2 - y) =
    # y [y_1 c_1 (y_2 - y) + y_2 c_2 (y_1 - y)], y = w^2, y_k = short w_k^2, c_k = C_mk / C, in units of (1 GHz)^2
    resonator, shorts, ratios = 4.4, (4.0, 4.7), (0.05, 0.1)
    modes = []
    for name, value, ratio, sign in zip('ab', shorts, ratios, (1.0, -1.0)):
        charge = sign * _TWO_PI * value * 1e9 * math.sqrt(ratio * total * mass)
        numbers = electromechanical_coupling(charge, mass, value * 1e9, total, resonator * 1e9)
        modes.append(TransducerMode(name, numbers['loaded_frequency'], _GAMMA,
                                    microwave_coupling=numbers['coupling']))
    system = Transducer(MicrowaveResonator(resonator * 1e9, _KAPPA_E), modes, _optical_channels(), -4e10,
                        'bus').system
    size = 2 * (system.n_modes - 1)   # the light (last mode) is not coupled here
    rates = np.linalg.eigvals((symplectic_form(system.n_modes) @ system.hamiltonian)[:size, :size]).imag
    found = np.sort(rates[rates > 0.0]) / _TWO_PI / 1e9
    first, second = (np.poly1d([-1.0, value ** 2]) for value in shorts)
    variable = np.poly1d([1.0, 0.0])
    equation = (np.poly1d([-1.0, resonator ** 2]) * first * second
                - variable * (shorts[0] ** 2 * ratios[0] * second + shorts[1] ** 2 * ratios[1] * first))
    expected = np.sort(np.sqrt(equation.roots.real))
    add('normal_mode_count', found.size == expected.size == 3, value=found.tolist())
    if found.size == expected.size:
        _close(add, 'normal_modes_vs_circuit', found, expected, _ROOTS)


def _check_line(add):
    """line_coupling against the complex resonance of the loaded circuit: w^2 = w_s^2 (1 + i w C_m / (1 / Z + i w
    C_0)) (exp(+i w t), decay rate 2 Im w)."""
    from .transducer import line_coupling
    clamped, motional, impedance, omega_s = 3e-13, 3e-17, 50.0, _TWO_PI * _OMEGA
    omega = complex(omega_s)
    for _ in range(40):   # contraction by ~ C_m / C_0
        omega = omega_s * np.sqrt(1.0 + 1j * omega * motional / (1.0 / impedance + 1j * omega * clamped))
    numbers = line_coupling(motional, _OMEGA, clamped, impedance)
    _close(add, 'line_linewidth', numbers['linewidth'], 2.0 * omega.imag / _TWO_PI, _FIRST_ORDER)
    _close(add, 'line_shift', numbers['frequency_shift'], (omega.real - omega_s) / _TWO_PI, _FIRST_ORDER)


def _check_conversion(add):
    """Peak efficiency and bandwidth in the resolved limit (resonator and line), reciprocity and commutators of two
    vibrations of opposite sign beside a detuned resonator, the build from an OptomechanicalSystem, no light."""
    from .optomechanics import Drive, MechanicalMode, optomechanics, static_pull
    from .transducer import MicrowaveResonator, Transducer, TransducerMode, TransmissionLine
    mode = TransducerMode('m', _OMEGA, _GAMMA, 0.0, _G_OM, _G_EM)
    c_em, c_om = 4.0 * _G_EM ** 2 / (_KAPPA_E * _GAMMA), 4.0 * _G_OM ** 2 / (_KAPPA_O * _GAMMA)
    peak = _ESCAPE_E * _ESCAPE_O * 4.0 * c_em * c_om / (1.0 + c_em + c_om) ** 2
    numbers = _transducer(mode).summary()
    _close(add, 'peak_efficiency', numbers['peak_efficiency'], peak, _RESOLVED)
    _close(add, 'reported_closed_form', numbers['efficiency_resolved'], peak, _ROUND_OFF)
    _close(add, 'bandwidth', numbers['bandwidth'], _GAMMA * (1.0 + c_em + c_om), _BANDWIDTH)
    _small(add, 'peak_position', abs(numbers['peak_frequency'] - _OMEGA) / numbers['bandwidth'], 1e-3)

    line_width = 2e3
    line = Transducer(TransmissionLine(), TransducerMode('m', _OMEGA, _GAMMA, 0.0, _G_OM, line_linewidth=line_width),
                      _optical_channels(), -_OMEGA, 'bus').summary()
    total = _GAMMA + line_width
    c_line = 4.0 * _G_OM ** 2 / (_KAPPA_O * total)
    _close(add, 'line_peak_efficiency', line['peak_efficiency'],
           _ESCAPE_O * line_width / total * 4.0 * c_line / (1.0 + c_line) ** 2, _RESOLVED)
    _close(add, 'line_bandwidth', line['bandwidth'], total * (1.0 + c_line), _BANDWIDTH)

    pair = (mode, TransducerMode('n', _OMEGA + 2e6, 3e3, 0.0, _G_OM, -2.0 * _G_EM))
    line_pair = (TransducerMode('m', _OMEGA, _GAMMA, 0.0, _G_OM, line_linewidth=2e3),
                 TransducerMode('n', _OMEGA + 2e4, 3e3, 0.0, _G_OM, line_linewidth=-5e3))
    frequencies = _OMEGA + np.linspace(-3e6, 5e6, 41)
    for label, transducer in (
            ('resonator', _transducer(pair, frequency=_OMEGA + 5e5, detuning=-_OMEGA - 3e5)),
            ('line', Transducer(TransmissionLine(0.0, 0.5), line_pair, _optical_channels(), -_OMEGA, 'bus')),
            ('broad', _transducer(TransducerMode('m', _OMEGA, _GAMMA, 0.0, _G_BROAD, _G_EM),
                                  channels=_optical_channels(_KAPPA_BROAD)))):
        point = transducer.scattering(frequencies)
        scale = float(np.max(point['efficiency_up']))
        add(f'{label}_converts', scale > 1e-3, value=scale)
        _small(add, f'{label}_reciprocity', np.max(np.abs(point['efficiency_up'] - point['efficiency_down'])) / scale,
               _RESONANT)
        _small(add, f'{label}_commutators', transducer.model.output_commutator_error(frequencies), _RESONANT)
        direct, conjugate = transducer.amplitudes(frequencies)
        balance = np.sum(np.abs(direct) ** 2 - np.abs(conjugate) ** 2, axis=2)
        _small(add, f'{label}_photon_balance', np.max(np.abs(balance - 1.0)), _RESONANT)

    vibration = MechanicalMode('m', _OMEGA, _OMEGA / _GAMMA, 1e3, zero_point_motion=1e-15)
    power = _drive_power(_KAPPA_O, _ESCAPE_O * _KAPPA_O, -_OMEGA, (_G_OM / 1e3) ** 2, static_pull([vibration]))
    driven = optomechanics(_OPTICAL_FREQUENCY, _optical_channels(), [vibration], Drive('bus', power, -_OMEGA))
    built = Transducer.from_optomechanics(
        driven, MicrowaveResonator(_OMEGA, _ESCAPE_E * _KAPPA_E, (1.0 - _ESCAPE_E) * _KAPPA_E), {'m': _G_EM}).summary()
    _close(add, 'from_optomechanics', built['peak_efficiency'], peak, _RESOLVED)

    dark = _transducer(TransducerMode('m', _OMEGA, _GAMMA, 0.0, 0.0, _G_EM)).summary()
    add('no_light_no_conversion', dark['peak_efficiency'] == 0.0 and math.isinf(dark['added_noise_up'])
        and math.isinf(dark['added_noise_down']), value=dark['peak_efficiency'])


def _check_noise(add):
    """Added noise at the peak: the vibration's bath n_th / (eta_e C_em) up and n_th / (eta_o C_om) down, the circuit's
    loss (1 - eta_e) n / eta_e up, the wrong optical sideband A_+ / (eta_e Gamma_e) up and A_+ / (eta_o A_-) down; the
    parts add up."""
    from .optomechanics import sideband_rates
    from .transducer import TransducerMode
    bath, circuit = 0.8, 0.3
    warm = _transducer(TransducerMode('m', _OMEGA, _GAMMA, _temperature(bath), _G_OM, _G_EM),
                       _temperature(circuit)).summary()
    c_em, c_om = 4.0 * _G_EM ** 2 / (_KAPPA_E * _GAMMA), 4.0 * _G_OM ** 2 / (_KAPPA_O * _GAMMA)
    up, down = warm['noise_by_input_up'], warm['noise_by_input_down']
    _close(add, 'vibration_noise_up', up['m_bath'], bath / (_ESCAPE_E * c_em), _RESOLVED)
    _close(add, 'vibration_noise_down', down['m_bath'], bath / (_ESCAPE_O * c_om), _RESOLVED)
    _close(add, 'circuit_noise_up', up['microwave_loss'], (1.0 - _ESCAPE_E) * circuit / _ESCAPE_E, _RESOLVED)
    for direction, shares in (('up', up), ('down', down)):
        _close(add, f'noise_shares_{direction}', sum(shares.values()), warm[f'added_noise_{direction}'], _ROUND_OFF)
        _close(add, f'noise_parts_{direction}',
               warm[f'thermal_noise_{direction}'] + warm[f'amplification_noise_{direction}'],
               warm[f'added_noise_{direction}'], _ROUND_OFF)

    cold = _transducer(TransducerMode('m', _OMEGA, _GAMMA, 0.0, _G_BROAD, _G_EM),
                       channels=_optical_channels(_KAPPA_BROAD)).summary()
    peak = _TWO_PI * cold['peak_frequency']
    cooling, heating = sideband_rates(_TWO_PI * _G_BROAD, _TWO_PI * _KAPPA_BROAD, -_TWO_PI * _OMEGA, peak)
    kappa = _TWO_PI * _KAPPA_E
    electric = (_TWO_PI * _G_EM) ** 2 * kappa / (0.25 * kappa ** 2 + (_TWO_PI * _OMEGA - peak) ** 2)
    _close(add, 'sideband_noise_up', cold['added_noise_up'], heating / (_ESCAPE_E * electric), _SIDEBAND)
    _close(add, 'sideband_noise_down', cold['added_noise_down'], heating / (_ESCAPE_O * cooling), _SIDEBAND)


def _check_refusals(add):
    """Squeezed light, a loss channel as the port, the wrong kind of microwave rate, an instability, open below short, a
    total capacitance below the electrode's, a line without coupling."""
    from .gaussian import DecayChannel, UnstableSystemError, squeezed_input
    from .transducer import (MicrowaveResonator, Transducer, TransducerMode, TransmissionLine,
                             coupling_from_frequencies)
    mode = TransducerMode('m', _OMEGA, _GAMMA, 0.0, _G_OM, _G_EM)
    resonator = MicrowaveResonator(_OMEGA, _KAPPA_E)
    _raises(add, 'squeezed_light_refused', lambda: _transducer(
        mode, channels=[DecayChannel('bus', _KAPPA_O, input_covariance=squeezed_input(3.0))]))
    _raises(add, 'loss_as_port_refused', lambda: Transducer(resonator, mode, _optical_channels(), -_OMEGA,
                                                            'absorption'))
    _raises(add, 'coupling_on_a_line_refused', lambda: Transducer(TransmissionLine(), mode, _optical_channels(),
                                                                  -_OMEGA, 'bus'))
    _raises(add, 'unconnected_line_refused', lambda: Transducer(
        TransmissionLine(), TransducerMode('m', _OMEGA, _GAMMA, 0.0, _G_OM), _optical_channels(), -_OMEGA, 'bus'))
    # blue: C_om = 3.6 against 1 + C_em = 2.6
    _raises(add, 'blue_instability_refused', lambda: _transducer(mode, detuning=_OMEGA), UnstableSystemError)
    _raises(add, 'open_below_short_refused', lambda: coupling_from_frequencies(5e9, 4.9e9, 1e-15, 1e-14))
    _raises(add, 'capacitance_below_electrode_refused', lambda: coupling_from_frequencies(5e9, 5.1e9, 1e-14, 1e-15))
