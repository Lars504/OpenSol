"""Self-test checks of the circuit package (CPU, no model run) against closed forms: Kerr resonator bistability (onset
and hysteresis turning points from root counting, network continuation and time-domain sweeps; the Duffing-table
conversion against physics.mechanics.duffing), linear networks (coupler S-parameters, unitarity and reciprocity, a
delay-line cascade, line fits, time domain vs frequency domain, a Kerr network with a delay line, junctions, a diode,
noise) and envelopes (CW signs, loss, the fundamental and second-order solitons, split-step order), and the resonator in
time (table rows, two ports, varying drives, thermal noise, lost states). The SelfTestCases that run them live in
model.selftests_analytic, which passes its SubChecks.add."""
import math

import numpy as np

from ..core.model_check import ModelCheck
from ..model.selftest_helpers import max_relative_error, raises

# Numbers: a 400 MHz mode of 3e-15 kg, hardening backbone 2e13 1/m^2, intrinsic and external Q 2e4 (reflection port)
_FREQUENCY = 400e6               # Hz
_MODAL_MASS = 3e-15              # kg
_BACKBONE = 2e13                 # 1/m^2
_QUALITY = 2e4                   # intrinsic and external Q
_NETWORK_FREQUENCY = 1e9         # Hz, network checks
_KAPPA = 1e6                     # rad/s, the network checks' rate unit
# Tolerances (relative unless named otherwise) and why:
_EXACT = 1e-12          # identities of closed forms on the same numbers (round-off only)
_ROUND_OFF_Q = 1e-10    # identities through j (omega - omega0) at omega0 / kappa ~ 1e4: eps x Q and margin
_CLOSED = 1e-9          # two closed forms (quadratic vs u+- turning points, quartic vs quadratic) or root polishes
_BISECTION = 1e-9       # fold powers / detunings from root-count bisection (real-root test band ~1e-14 in p)
_CONTINUATION = 1e-8    # folds from the arclength bisection (corrector |R| <= 1e-12 of the drive)
_ONSET_OFFSET = 1e-4    # the onset detuning bracketed at sqrt(3) (1 -+ 1e-4)
_ONSET_POWER = 5e-4     # fold powers at d = sqrt(3) (1 + 1e-4) vs P_c: slope dp/dd = 4/3 there, ~1.5e-4
_FOLD_MARGIN = 0.03     # sweep points closer than 3 % to a fold are left out (critical slowing down)
_SETTLED = 1e-6         # sweep energies vs branch roots: residual 1e-11 / (growth rate >~ 0.1 kappa / 2) ~ 1e-10
_TIME_DOMAIN = 1e-8     # settled time-domain outputs / modes vs frequency-domain solutions (transients ~ e^-40)
_FIT = 1e-7             # line fits of exact synthetic data (lm to round-off, scaled axis)
_SOLITON = 1e-4         # fundamental soliton over 5 L_D at h = L_D / 200: Strang error ~1.1e-5 of the peak amplitude
_SPLIT_ORDER = (1.6, 2.4)   # observed order of the split step between h = L_D / 100 and L_D / 200
_LINEAR_TIME = 1e-12    # a linear mode under straight-line drives: exact at any step
_KERR_TIME = 1e-4       # Kerr runs in time: step of resonator_dynamics.STEP (1e-6 to 1e-5) and margin
_EQUIPARTITION = 0.02   # mean energy / k_B T of 8e4 nearly independent samples (standard error 4e-3)
_NETWORK_EQUIPARTITION = 0.05   # the same of a network, 2e4 samples (standard error 7e-3, the largest of nine entries)
_LOST_FRACTION, _LOST_ERROR = 0.244, 0.003   # of state_loss's case: 2 x 1e4 runs of the stochastic Heun scheme
_SECOND_ORDER = 2e-3    # N = 2 soliton back at z0 with h = z0 / 2000 (compressed 4x mid-period), of its peak power


# ---- helpers ----
def _close(add, name, value, expected, tolerance, scale=None, **details):
    """Pass when max |value - expected| / scale (default max |expected|) is finite and <= tolerance."""
    error = max_relative_error(value, expected, scale)
    scalar = np.ndim(value) == 0 and not np.iscomplexobj(value)
    add(name, math.isfinite(error) and error <= tolerance, value=float(value) if scalar else None,
        expected=float(expected) if scalar and np.ndim(expected) == 0 else None, error=error, tolerance=tolerance,
        **details)


def _raises(add, name, function, exceptions=ValueError):
    add(name, raises(function, exceptions))


def _transition(predicate, outside, inside, iterations=200):
    """The point between `outside` (predicate False) and `inside` (True) where the predicate changes (bisection)."""
    outside, inside = float(outside), float(inside)
    if predicate(outside) or not predicate(inside):
        return math.nan
    for _ in range(iterations):
        middle = 0.5 * (outside + inside)
        if middle in (outside, inside):
            break
        if predicate(middle):
            inside = middle
        else:
            outside = middle
    return 0.5 * (outside + inside)


def _window(counts):
    """(first, last) index of the one contiguous run of three-root samples strictly inside the scan, else None."""
    three = np.flatnonzero(counts == 3)
    if three.size == 0 or three[0] == 0 or three[-1] == counts.size - 1 or three[-1] - three[0] + 1 != three.size:
        return None
    return int(three[0]), int(three[-1])


def _resonator():
    from .resonators import KerrResonator, decay_rate
    omega0 = 2.0 * math.pi * _FREQUENCY
    return KerrResonator.from_duffing(_FREQUENCY, _MODAL_MASS, _BACKBONE, _QUALITY, decay_rate(omega0, _QUALITY),
                                      'reflection')


# ---- bistability ----
def check_circuit_bistability(add):
    """Kerr resonator: closed-form onset, turning points by root counting, continuation folds and stability, time-
    domain sweeps on each branch, the softening mirror and the Duffing-table cross-check."""
    import dataclasses

    from .resonators import SQRT3, KerrResonator
    resonator = _resonator()
    kappa, kerr, kappa_e = resonator.kappa, resonator.kerr, resonator.kappa_e
    half = 0.5 * kappa
    onset = resonator.bistability_onset()
    power_c = kappa ** 3 / (3.0 * SQRT3 * kerr * kappa_e)
    _close(add, 'onset_detuning', onset['detuning'], SQRT3 * half, _EXACT)
    _close(add, 'onset_power', onset['power'], power_c, _EXACT)
    _close(add, 'onset_power_side', dataclasses.replace(resonator, geometry='side').bistability_onset()['power'],
           2.0 * power_c, _EXACT, note='side / inline: kappa_in = kappa_e / 2')
    _close(add, 'onset_cusp_energy', onset['energy'], kappa / (SQRT3 * kerr), _EXACT)

    def three(detuning):
        return lambda power: bool(resonator.steady_state(detuning, power)['n_roots'] == 3)

    # onset by root counting: none below sqrt(3) (1 - 1e-4) on a power scan, three roots just above
    below = resonator.steady_state(onset['detuning'] * (1.0 - _ONSET_OFFSET), power_c * np.linspace(0.5, 2.0, 4001))
    add('onset_single_below', bool(np.all(below['n_roots'] == 1)), value=int(np.sum(below['n_roots'] == 3)))
    above = onset['detuning'] * (1.0 + _ONSET_OFFSET)
    folds = resonator.fold_powers(above)
    middle = 0.5 * (folds['up'] + folds['down'])
    predicate = three(above)
    add('onset_three_above', predicate(middle), value=float(middle))
    up = _transition(predicate, middle * (1.0 + 1e-3), middle)
    down = _transition(predicate, middle * (1.0 - 1e-3), middle)
    _close(add, 'onset_fold_powers', [up, down], power_c, _ONSET_POWER)

    # turning points at d = 3 and 5: closed forms (quadratic vs u+-) and root-count bisection
    for d in (3.0, 5.0):
        detuning = d * half
        closed = resonator.fold_powers(detuning)
        root = math.sqrt(d * d - 3.0)
        u_low, u_high = (2.0 * d - root) / 3.0, (2.0 * d + root) / 3.0
        scale = half ** 3 / (kerr * kappa_e)
        _close(add, f'fold_up_closed_d{d:g}', closed['up'], u_low * ((d - u_low) ** 2 + 1.0) * scale, _CLOSED)
        _close(add, f'fold_down_closed_d{d:g}', closed['down'], u_high * ((d - u_high) ** 2 + 1.0) * scale, _CLOSED)
        powers = np.geomspace(0.5 * closed['down'], 2.0 * closed['up'], 400)
        window = _window(resonator.steady_state(detuning, powers)['n_roots'])
        if window is None:
            add(f'fold_root_count_d{d:g}', False, message='no single interior window of three roots on the scan')
            continue
        predicate = three(detuning)
        numeric = [_transition(predicate, powers[window[1] + 1], powers[window[1]]),
                   _transition(predicate, powers[window[0] - 1], powers[window[0]])]
        _close(add, f'fold_root_count_d{d:g}', numeric, [closed['up'], closed['down']], _BISECTION,
               scale=closed['down'])

    # fold detunings at twice the onset power: quartic vs root counting, and vs the fold powers there
    power = 2.0 * power_c
    window_detunings = resonator.fold_detunings(power)
    detunings = np.linspace(0.0, 10.0, 2001) * half
    window = _window(resonator.steady_state(detunings, power)['n_roots'])
    if window is None:
        add('fold_detunings_root_count', False, message='no single interior window of three roots on the scan')
    else:
        def predicate(value):
            return bool(resonator.steady_state(value, power)['n_roots'] == 3)
        numeric = [_transition(predicate, detunings[window[0] - 1], detunings[window[0]]),
                   _transition(predicate, detunings[window[1] + 1], detunings[window[1]])]
        _close(add, 'fold_detunings_root_count', numeric, [window_detunings['low'], window_detunings['high']],
               _BISECTION)
    _close(add, 'fold_detunings_vs_powers', [resonator.fold_powers(window_detunings['low'])['up'],
                                             resonator.fold_powers(window_detunings['high'])['down']], power, _CLOSED)

    # softening mirror
    softening = dataclasses.replace(resonator, kerr=-kerr)
    grid = np.linspace(-1.0, 8.0, 91) * half
    mirrored = softening.steady_state(-grid, power)['energy']
    original = resonator.steady_state(grid, power)['energy']
    add('softening_mirror', bool(np.array_equal(np.isnan(mirrored), np.isnan(original))
                                 and max_relative_error(np.nan_to_num(mirrored), np.nan_to_num(original)) <= _EXACT))
    _close(add, 'softening_onset_detuning', softening.bistability_onset()['detuning'], -SQRT3 * half, _EXACT)

    _check_continuation(add, resonator)
    _check_sweeps(add, resonator)
    _check_duffing(add)
    _raises(add, 'refuses_negative_rate', lambda: KerrResonator(1.0, -1.0))
    _raises(add, 'refuses_linear_onset', lambda: dataclasses.replace(resonator, kerr=0.0).bistability_onset())
    _raises(add, 'refuses_power_without_port',
            lambda: dataclasses.replace(resonator, kappa_e=0.0).fold_powers(3.0 * half))
    _raises(add, 'refuses_zero_drive_sweep', lambda: resonator.sweep(3.0 * half, powers=[0.0]))


def _check_continuation(add, resonator):
    """One-mode CircuitNetwork (reflection port) continued along power at d = 3 and along frequency at 2 P_c."""
    from .network import CircuitNetwork
    half = 0.5 * resonator.kappa
    network = CircuitNetwork([resonator.omega0], kappa_i=resonator.kappa_i, kerr=[resonator.kerr])
    network.add_port(0, resonator.kappa_e, 'port')
    detuning = 3.0 * half
    folds = resonator.fold_powers(detuning)
    path = network.continuation([math.sqrt(1e-3 * folds['down'])], resonator.omega0 + detuning, vary='power',
                                stop=3.0 * folds['up'])
    found = [fold['parameter'] for fold in path['folds']]
    if len(found) != 2:
        add('continuation_power_folds', False, value=len(found), message='expected two folds (up, then down)')
    else:
        _close(add, 'continuation_power_folds', found, [folds['up'], folds['down']], _CONTINUATION,
               scale=folds['down'])
    regular = ~path['fold']
    add('continuation_stability', bool(np.array_equal(path['stable'][regular], path['segment'][regular] != 1)),
        value=int(np.sum(path['stable'][regular] != (path['segment'][regular] != 1))),
        note='stable except on the middle branch (segment 1)')
    roots = resonator.steady_state(detuning, path['parameter'])['energy']
    energy = path['energies'][:, 0]
    error = np.nanmin(np.abs(roots - energy[:, None]), axis=1) / resonator.bistability_onset()['energy']
    _close(add, 'continuation_on_cubic', error[regular], 0.0, _CLOSED, scale=1.0,
           note='fold points left out: the cubic roots there are double (eig accuracy ~1e-8)')
    reflection = path['outputs'][:, 0] / np.sqrt(path['parameter'])
    _close(add, 'continuation_reflection', reflection, resonator.scattering(detuning, energy)['S11'], _CLOSED)

    power = 2.0 * resonator.bistability_onset()['power']
    window = resonator.fold_detunings(power)
    sweep = network.continuation([math.sqrt(power)], resonator.omega0 - 4.0 * half, vary='frequency',
                                 stop=resonator.omega0 + 2.0 * window['high'] + 4.0 * half)
    found = [fold['parameter'] - resonator.omega0 for fold in sweep['folds']]
    if len(found) != 2:
        add('continuation_frequency_folds', False, value=len(found), message='expected two folds (high, then low)')
    else:
        _close(add, 'continuation_frequency_folds', found, [window['high'], window['low']], _CONTINUATION,
               scale=window['low'])


def _check_sweeps(add, resonator):
    """Up and down power sweeps at d = 3 (one batch of two) settle on the lower / upper branch and jump between the
    grid points around the closed-form fold powers."""
    detuning = 1.5 * resonator.kappa
    folds = resonator.fold_powers(detuning)
    grid = np.geomspace(0.6 * folds['down'], 1.5 * folds['up'], 25)
    grid = grid[(np.abs(grid / folds['down'] - 1.0) > _FOLD_MARGIN) & (np.abs(grid / folds['up'] - 1.0) > _FOLD_MARGIN)]
    bistable = int(np.sum((grid > folds['down']) & (grid < folds['up'])))
    add('sweep_grid_bistable_points', bistable >= 3, value=bistable)
    sweep = resonator.sweep(detuning, powers=np.stack([grid, grid[::-1]], axis=1), tolerance=1e-11)
    roots = resonator.steady_state(detuning, grid)['energy']
    expected_up = np.where(grid < folds['up'], roots[:, 0], roots[:, 2])
    expected_down = np.where(grid > folds['down'], roots[:, 2], roots[:, 0])
    _close(add, 'sweep_up_branch', sweep['energy'][:, 0] / expected_up, 1.0, _SETTLED)
    _close(add, 'sweep_down_branch', sweep['energy'][::-1, 1] / expected_down, 1.0, _SETTLED)
    inside = (grid > folds['down']) & (grid < folds['up'])
    gap = np.min(roots[inside, 2] / roots[inside, 0]) if np.any(inside) else math.nan
    add('sweep_hysteresis', bool(gap > 1.5), value=float(gap), note='upper / lower energy inside the window')


def _check_duffing(add):
    """The Duffing-table conversion vs physics.mechanics.duffing on the same numbers: critical force and amplitude,
    and the response roots (scaled_response_roots) at twice the critical drive."""
    from ..physics.mechanics import duffing
    from .resonators import (KerrResonator, drive_rate_from_force, force_from_drive_rate, modal_amplitude,
                             modal_energy)
    omega0 = 2.0 * math.pi * _FREQUENCY
    driven = KerrResonator.from_duffing(_FREQUENCY, _MODAL_MASS, _BACKBONE, _QUALITY)   # portless: a modal force
    stiffness = omega0 * omega0 * _MODAL_MASS
    onset = driven.bistability_onset()
    _close(add, 'duffing_critical_force', force_from_drive_rate(onset['drive_rate'], _MODAL_MASS),
           duffing.critical_drive_force(stiffness, _BACKBONE, _QUALITY), _CLOSED)
    _close(add, 'duffing_critical_amplitude', modal_amplitude(onset['peak_energy'], _MODAL_MASS, omega0),
           duffing.critical_amplitude(_BACKBONE, _QUALITY), _CLOSED)
    amplitude = 1e-9
    _close(add, 'duffing_kerr_shift', driven.kerr * modal_energy(amplitude, _MODAL_MASS, omega0),
           omega0 * _BACKBONE * amplitude ** 2, _EXACT, note='K E = omega0 kappa_b a^2')
    force = float(force_from_drive_rate(2.0 * onset['drive_rate'], _MODAL_MASS))
    gamma, b = omega0 / (2.0 * _QUALITY), _BACKBONE * omega0
    detunings = np.linspace(-2.0, 10.0, 241) * gamma
    drive = force / (2.0 * _MODAL_MASS * omega0)
    scaled = duffing.scaled_response_roots(detunings / gamma, drive ** 2 * abs(b) / gamma ** 3, math.copysign(1.0, b))
    reference = np.sqrt(scaled * gamma / abs(b))
    energies = driven.steady_state(detunings, drive_rate=drive_rate_from_force(force, _MODAL_MASS))['energy']
    circuit = modal_amplitude(energies, _MODAL_MASS, omega0)
    same = np.array_equal(np.isnan(circuit), np.isnan(reference))
    add('duffing_bistable_samples', bool(np.any(np.isfinite(reference[:, 1]))),
        value=int(np.sum(np.isfinite(reference[:, 1]))))
    if same:
        _close(add, 'duffing_response_roots', np.nan_to_num(circuit), np.nan_to_num(reference), _CLOSED)
    else:
        add('duffing_response_roots', False, message='the branch patterns (NaN middle roots) differ')


# ---- the resonator in time ----
def check_circuit_resonator_time(add):
    """KerrResonator from rows of result tables, two unequal ports, a background (fano_phase), evolve (varying
    drives, noise) and state_loss."""
    import dataclasses

    from .network import CircuitNetwork
    from .resonators import KerrResonator, fit_resonance, modal_energy
    from .sparameter_network import Circuit, Component, partial_reflector, phase_shifter
    omega0 = 2.0 * math.pi * _FREQUENCY
    left, right, internal = 3e4, 1e4, 2e4
    row = {'resonance_number': 1, 'frequency': _FREQUENCY, 'q_factor': omega0 / (left + right + internal),
           'modal_mass': _MODAL_MASS, 'amplitude_frequency_coefficient': _BACKBONE, 'loss_rate_left': left,
           'loss_rate_right': right, 'loss_rate_internal': internal}
    drum = KerrResonator.from_resonance_row(row, 'left', 'right')
    _close(add, 'row_rates', [drum.kappa_e, drum.kappa_out, drum.kappa_i], [left, right, internal], _EXACT)
    amplitude = 3e-9
    _close(add, 'row_kerr', drum.kerr * modal_energy(amplitude, _MODAL_MASS, omega0) / omega0,
           _BACKBONE * amplitude ** 2, _EXACT, note='f = f0 (1 + c a^2)')
    _close(add, 'row_other_port_is_loss', KerrResonator.from_resonance_row(row, 'left').kappa_i, right + internal,
           _EXACT)
    bare = {key: value for key, value in row.items() if not key.startswith('loss_rate')}
    split = KerrResonator.from_resonance_row({'columns': list(bare), 'rows': [list(bare.values())]}, kappa_e=left,
                                             kappa_out=right)
    add('row_split_given', max_relative_error([split.kappa_i, split.kappa], [internal, drum.kappa]) <= _CLOSED)
    for name, wrong in (('port_unnamed', row), ('unsplit_loss', bare), ('lossless', {**bare, 'q_factor': math.inf}),
                        ('loss_in_hz', {**row, 'loss_rate_left': left / (2.0 * math.pi)})):
        _raises(add, f'row_refuses_{name}', lambda wrong=wrong: KerrResonator.from_resonance_row(wrong))
    _raises(add, 'row_refuses_nan', lambda: KerrResonator.from_resonance_row({**row, 'modal_mass': math.nan}, 'left'))
    _raises(add, 'row_refuses_linear', lambda: KerrResonator.from_resonance_row(
        {key: value for key, value in row.items() if key != 'amplitude_frequency_coefficient'}, 'left'))

    # two unequal ports against the network, and the power balance of both branches
    detunings = np.linspace(-3.0, 3.0, 13) * drum.kappa
    network = CircuitNetwork([omega0], internal)
    network.add_port(0, left, 'left')
    network.add_port(0, right, 'right')
    matrix, found = network.s_matrix(omega0 + detunings), drum.scattering(detunings)
    _close(add, 'two_port_network', [matrix[:, 0, 0], matrix[:, 1, 0]], [found['S11'], found['S21']], _ROUND_OFF_Q)
    detuning = 1.5 * drum.kappa
    folds = drum.fold_powers(detuning)
    power = 0.5 * (folds['up'] + folds['down'])
    states = drum.steady_state(detuning, power)
    lower, upper = states['amplitude'][0], states['amplitude'][2]
    waves = drum.outgoing_waves(states['amplitude'], math.sqrt(power))
    _close(add, 'power_balance', sum(np.abs(wave) ** 2 for wave in waves.values()) + internal * states['energy'],
           power, _EXACT, scale=power)

    # a way past the mode: two weak reflectors around a side mode, exact, against the resonator its fitted line gives
    bare = KerrResonator(omega0, internal, left + right, geometry='side')

    def matrix_of(frequency):
        found = bare.scattering(2.0 * math.pi * frequency - omega0)
        return np.moveaxis(np.array([[found['S11'], found['S21']], [found['S21'], found['S11']]]), 2, 0)

    chain, detunings = Circuit(), np.linspace(-6.0, 6.0, 61) * bare.kappa
    names = ('mirror_1', 'path_1', 'mode', 'path_2', 'mirror_2')
    for name, part in zip(names, (partial_reflector(0.06), phase_shifter(1.1), Component(('in', 'out'), matrix_of),
                                  phase_shifter(1.1), partial_reflector(0.06))):
        chain.add(name, part)
    for first, second in zip(names, names[1:]):
        chain.connect(f'{first}.out', f'{second}.in')
    chain.expose('mirror_1.in', 'left')
    chain.expose('mirror_2.out', 'right')
    matrix = chain.solve((omega0 + detunings) / (2.0 * math.pi)).s
    fit = fit_resonance(omega0 + detunings, np.abs(matrix[:, 1, 0]) ** 2, 'side', fano=True)
    skewed = KerrResonator(fit['omega0'], fit['kappa_i'], fit['kappa_e'], drum.kerr, 'side',
                           fano_phase=fit['fano_phase'])
    found = skewed.scattering(omega0 + detunings - skewed.omega0)
    _close(add, 'fano_against_circuit', np.abs([found['S11'], found['S21']]),
           np.abs([matrix[:, 0, 0], matrix[:, 1, 0]]), _FIT, scale=1.0, note=f"fano_phase {fit['fano_phase']:.3f} rad")
    half = 0.5 * bare.kappa_e
    turned = KerrResonator(omega0, internal, half, 0.0, 'two_port', half, 0.4 - 0.5 * math.pi).scattering(detunings)
    _close(add, 'side_is_two_port', dataclasses.replace(bare, fano_phase=0.4).scattering(detunings)['S21'],
           -np.exp(0.4j) * turned['S21'], _EXACT)
    for name, mode in (('side', skewed), ('inline', dataclasses.replace(skewed, geometry='inline')),
                       ('two_port', dataclasses.replace(drum, fano_phase=0.6))):
        states = mode.steady_state(detuning, power)
        waves = mode.outgoing_waves(states['amplitude'], math.sqrt(power))
        left_over = sum(np.abs(wave) ** 2 for wave in waves.values()) + mode.kappa_i * states['energy']
        _close(add, f'power_balance_{name}_background', left_over[[0, 2]], power, _EXACT, scale=power)
    _raises(add, 'refuses_reflection_background', lambda: KerrResonator(omega0, internal, left, fano_phase=0.1))

    # a drive that jumps, against the closed form; a drive turning its phase = a detuned one
    linear, unit = dataclasses.replace(drum, kerr=0.0), 1.0 / drum.kappa
    times = np.linspace(0.0, 10.0, 6) * unit
    settled = linear.steady_state(detuning, power)['amplitude'][0]
    rate = -1j * detuning - 0.5 * drum.kappa
    _close(add, 'ring_up', linear.evolve(times, power=power, detuning=detuning)['amplitude'],
           settled * (1.0 - np.exp(rate * times)), _LINEAR_TIME, scale=abs(settled))
    rung = linear.evolve(times, wave=0.0, detuning=detuning, initial=settled)
    _close(add, 'ring_down_wave', rung['transmitted'], math.sqrt(right) * settled * np.exp(rate * times), _LINEAR_TIME)
    turning = drum.evolve(times, power=power, phase=lambda t: detuning * t)['amplitude']
    detuned = drum.evolve(times, power=power, detuning=detuning)['amplitude']
    _close(add, 'turning_phase_is_detuning', turning * np.exp(-1j * detuning * times), detuned, _KERR_TIME)
    _close(add, 'kerr_against_rk4', detuned[1], drum.integrate(detuning, times[1], 2e-3 * unit, power=power),
           _KERR_TIME)

    # the switch: a pulse takes the lower state to the upper one, where it stays; without it nothing happens
    times = np.linspace(0.0, 60.0, 61) * unit

    def pulse(t):
        return power + np.array([0.0, 6.0]) * folds['up'] * np.exp(-(t[:, None] / unit - 6.0) ** 2 / 2.0)

    switched = drum.evolve(times, power=pulse, detuning=detuning, initial=lower)
    _close(add, 'pulse_switches', switched['amplitude'][-1], [lower, upper], _KERR_TIME)

    # noise: equipartition, correlation, and the loss of the upper state against another scheme
    boltzmann = 1.380649e-23
    warm = linear.evolve(np.arange(0.0, 820.0, 2.0) * unit, wave=0.0, detuning=detuning, runs=200, temperature=300.0,
                         seed=1)['amplitude'][10:]
    _close(add, 'equipartition', np.mean(np.abs(warm) ** 2), 300.0 * boltzmann, _EQUIPARTITION)
    correlation = np.mean(warm[1:] * np.conj(warm[:-1])) / (300.0 * boltzmann)
    _close(add, 'noise_correlation', correlation, np.exp(rate * 2.0 * unit), _EQUIPARTITION, scale=1.0)
    memory = KerrResonator(omega0, 0.2 * _KAPPA, 0.8 * _KAPPA, kerr=0.03 * _KAPPA / (300.0 * boltzmann))
    folds = memory.fold_powers(1.5 * _KAPPA)
    held = folds['down'] + 0.3 * (folds['up'] - folds['down'])
    loss = memory.state_loss(1.5 * _KAPPA, 60.0 / _KAPPA, 300.0, power=held, runs=2000, seed=7)
    spread = math.hypot(loss['fraction_error'], _LOST_ERROR)
    add('state_loss', abs(loss['fraction'] - _LOST_FRACTION) <= 4.0 * spread, value=loss['fraction'],
        expected=_LOST_FRACTION, tolerance=4.0 * spread)
    add('state_loss_rare', memory.state_loss(1.5 * _KAPPA, 60.0 / _KAPPA, 30.0, power=held, runs=200)['lost'] == 0)
    _raises(add, 'refuses_quantum_noise', lambda: linear.evolve(times, wave=0.0, temperature=1e-3))


# ---- networks ----
def check_circuit_network(add):
    """Linear networks: couplers vs resonators.scattering, unitarity / reciprocity, Newton outputs vs S, a two-
    resonator delay-line cascade vs its closed form, guide and S21 line fits, resonance fits, time domain vs S, and a
    Kerr mode behind a delay line in time vs Newton, junctions, many runs at once, noise."""
    from .network import CircuitNetwork, DelayLine, guide_line, line_from_s21
    from .resonators import KerrResonator
    omega0 = 2.0 * math.pi * _NETWORK_FREQUENCY
    omegas = omega0 + np.linspace(-5.0, 5.0, 41) * _KAPPA
    kappa_i, kappa_e = 0.3 * _KAPPA, 0.7 * _KAPPA

    def single(geometry):
        return KerrResonator(omega0, kappa_i, kappa_e, geometry=geometry).scattering(omegas - omega0)

    port = CircuitNetwork([omega0], kappa_i)
    port.add_port(0, kappa_e, 'p')
    _close(add, 'coupler_port', port.s_matrix(omegas)[:, 0, 0], single('reflection')['S11'], _ROUND_OFF_Q)
    side = single('side')
    for parity, sign in (('even', 1.0), ('odd', -1.0)):
        bus = CircuitNetwork([omega0], kappa_i)
        bus.add_bus(0, kappa_e, ('l', 'r'), parity=parity)
        matrix = bus.s_matrix(omegas)
        _close(add, f'coupler_bus_{parity}', [matrix[:, 1, 0], matrix[:, 0, 0], matrix[:, 1, 1]],
               [side['S21'], sign * side['S11'], sign * side['S11']], _ROUND_OFF_Q)
    inline = CircuitNetwork([omega0], kappa_i)
    inline.add_port(0, 0.5 * kappa_e, 'a')
    inline.add_port(0, 0.5 * kappa_e, 'b')
    matrix, expected = inline.s_matrix(omegas), single('inline')
    _close(add, 'coupler_inline', [matrix[:, 1, 0], matrix[:, 0, 0]], [expected['S21'], expected['S11']],
           _ROUND_OFF_Q)

    # three coupled modes, a bus, a port, an odd bus and a line between the buses
    def chain(loss, transmission):
        network = CircuitNetwork(omega0 + np.array([-0.5, 0.2, 0.9]) * _KAPPA, kappa_i=loss * _KAPPA,
                                 couplings=[(0, 1, 0.4 * _KAPPA), (1, 2, 0.3 * _KAPPA)])
        network.add_bus(0, _KAPPA, ('a_l', 'a_r'))
        network.add_port(1, 0.5 * _KAPPA, 'b')
        network.add_bus(2, 0.8 * _KAPPA, ('c_l', 'c_r'), parity='odd')
        network.add_line('a_r', 'c_l', DelayLine(0.7, 3.0 / _KAPPA, omega0, transmission))
        return network

    lossless = chain(0.0, 1.0)
    add('network_ports', lossless.ports == ['a_l', 'b', 'c_r'], value=str(lossless.ports))
    matrix = lossless.s_matrix(omegas)
    product = np.conj(np.swapaxes(matrix, 1, 2)) @ matrix
    _close(add, 'unitarity_lossless', product, np.eye(3), _ROUND_OFF_Q, scale=1.0)
    lossy = chain(0.1, 0.8).s_matrix(omegas)
    largest = float(np.max(np.linalg.eigvalsh(np.conj(np.swapaxes(lossy, 1, 2)) @ lossy)))
    add('passive_lossy', largest <= 1.0 + _ROUND_OFF_Q, value=largest)
    _close(add, 'reciprocity', lossy, np.swapaxes(lossy, 1, 2), _ROUND_OFF_Q, scale=1.0)
    drive = np.array([0.3, 0.1j, -0.2]) * 1e-3
    newton = [lossless.steady_state(drive, omega)['outputs'] for omega in omegas[::8]]
    _close(add, 'newton_outputs_linear', np.array(newton), matrix[::8] @ drive, _ROUND_OFF_Q)

    # two side-coupled resonators joined by a guide: Redheffer cascade of resonators.scattering
    first = KerrResonator(omega0 - 0.3 * _KAPPA, 0.2 * _KAPPA, 0.6 * _KAPPA, geometry='side')
    second = KerrResonator(omega0 + 0.4 * _KAPPA, 0.1 * _KAPPA, 0.9 * _KAPPA, geometry='side')
    length, v_g, v_p, attenuation = 1e-3, 3000.0, 5000.0, 50.0
    line = guide_line(length, v_g, v_p, omega0, attenuation)
    cascade = CircuitNetwork([first.omega0, second.omega0], [first.kappa_i, second.kappa_i])
    cascade.add_bus(0, first.kappa_e, ('in', 'm1'))
    cascade.add_bus(1, second.kappa_e, ('m2', 'out'))
    cascade.add_line('m1', 'm2', line)
    a, b = first.scattering(omegas - first.omega0), second.scattering(omegas - second.omega0)
    t = math.exp(-0.5 * attenuation * length) * np.exp(-1j * (omega0 * length / v_p + (omegas - omega0) * length / v_g))
    loop = 1.0 - a['S11'] * t * t * b['S11']
    matrix = cascade.s_matrix(omegas)
    _close(add, 'cascade_closed_form', [matrix[:, 1, 0], matrix[:, 0, 0]],
           [a['S21'] * t * b['S21'] / loop, a['S11'] + a['S21'] ** 2 * t * t * b['S11'] / loop], _ROUND_OFF_Q)

    # lines from a guide's S21 (with dispersion)
    beta2 = 4e-12   # s^2/m: gdd (omega - omega_ref)^2 / 2 reaches 0.05 rad on the grid (phase round-off ~1e-10 rad)
    dispersive = guide_line(length, v_g, v_p, omega0, attenuation, beta2=beta2)
    fitted = line_from_s21(omegas, dispersive.transfer(omegas), dispersion=True)
    _close(add, 'line_fit_delay', fitted.delay, length / v_g, _CLOSED)
    _close(add, 'line_fit_dispersion', fitted.dispersion, beta2 * length, 1e-6)
    _close(add, 'line_fit_transfer', fitted.transfer(omegas), dispersive.transfer(omegas), _CLOSED)
    _raises(add, 'line_fit_refuses_gain', lambda: line_from_s21(omegas, 1.1 * line.transfer(omegas)))
    amplifier = 2.0 / math.sqrt(line.transmission) * line.transfer(omegas)   # |S21|^2 = 4
    _close(add, 'line_fit_gain_overridden', line_from_s21(omegas, amplifier, model_check=ModelCheck('warning', str))
           .transmission, 4.0, _CLOSED)

    _check_fits(add, omega0)

    # time domain vs S (the cascade, CW at one port) and a Kerr mode behind the line vs Newton
    omega = omega0 + 0.2 * _KAPPA
    drive = np.array([1e-3, 0.0])
    run = cascade.integrate(drive, omega, 80.0 / _KAPPA, 0.05 / _KAPPA, record_every=400)
    _close(add, 'time_domain_linear', run['outputs'][-1], cascade.s_matrix(omega)[0] @ drive, _TIME_DOMAIN,
           scale=abs(drive[0]))
    linear = cascade.steady_state(drive, omega)['energies'][0]
    kerr = CircuitNetwork([first.omega0, second.omega0], [first.kappa_i, second.kappa_i],
                          kerr=[0.2 * first.kappa / (2.0 * linear), 0.0])
    kerr.add_bus(0, first.kappa_e, ('in', 'm1'))
    kerr.add_bus(1, second.kappa_e, ('m2', 'out'))
    kerr.add_line('m1', 'm2', line)
    steady = kerr.steady_state(drive, omega)
    # the Kerr shift slows the transient (measured: 6e-3 left at 80 / kappa, 1e-7 at 320, 1e-14 at 640: ~3e-11 at 480)
    run = kerr.integrate(drive, omega, 480.0 / _KAPPA, 0.05 / _KAPPA, record_every=3200)
    _close(add, 'time_domain_kerr', run['final'], steady['amplitudes'], _TIME_DOMAIN)
    add('kerr_stability_undecided_with_lines', steady['stable'] is None)
    _raises(add, 'time_domain_refuses_dispersion', lambda: _dispersive_run(dispersive, omega0))
    _check_junctions(add, omega0)


def _check_junctions(add, omega0):
    """Junctions: a Mach-Zehnder interferometer from two splitters, unitarity with direct joins, a diode, in time
    without delays; runs at once against KerrResonator.evolve; noise against the theorem of fluctuation and
    dissipation, and its mean energy with a diode, a lossy line and couplings."""
    from .network import CircuitNetwork, DelayLine
    from .network_dynamics import _Setup, _accumulated, _matrix_phi, end_states
    from .resonators import KerrResonator
    from .sparameter_network import directional_coupler, isolator, partial_reflector, y_splitter
    omegas = omega0 + np.linspace(-3.0, 3.0, 7) * _KAPPA

    def interferometer(phase):
        network = CircuitNetwork([omega0], 0.1 * _KAPPA)
        network.add_port(0, _KAPPA, 'mode')
        network.add_junction(('in', 'upper', 'lower'), y_splitter())
        network.add_junction(('out', 'up', 'low'), y_splitter())
        network.add_line('upper', 'up')
        network.add_line('lower', 'low', DelayLine(phase, 0.0, omega0))
        return network.s_matrix(omega0)[0, 2, 1]

    phases = np.linspace(0.0, 3.0, 4)
    _close(add, 'interferometer', [interferometer(phase) for phase in phases],
           np.cos(0.5 * phases) * np.exp(-0.5j * phases), _EXACT)

    lossless = CircuitNetwork(omega0 + np.array([0.0, 0.4]) * _KAPPA, couplings=[(0, 1, 0.3 * _KAPPA)])
    lossless.add_bus(0, _KAPPA, ('a', 'b'))
    lossless.add_bus(1, 0.7 * _KAPPA, ('c', 'd'), 'odd')
    lossless.add_junction(('j1', 'j2', 'j3', 'j4'), directional_coupler(0.3))
    lossless.add_junction(('r1', 'r2'), partial_reflector(0.2))
    for pair in (('b', 'j1'), ('j3', 'r1'), ('r2', 'c')):
        lossless.add_line(*pair)
    matrix = lossless.s_matrix(omegas)
    _close(add, 'junctions_unitary', np.conj(np.swapaxes(matrix, 1, 2)) @ matrix, np.eye(4), _ROUND_OFF_Q, scale=1.0)

    # two modes behind each other, the second unheard by the first; lossy, without and with a delay
    def chain(delay):
        network = CircuitNetwork(omega0 + np.array([0.0, 0.3, -0.2]) * _KAPPA, np.array([0.1, 0.0, 0.2]) * _KAPPA,
                                 couplings=[(1, 2, 0.4 * _KAPPA)])
        network.add_port(0, _KAPPA, 'in')
        network.add_port(0, 0.8 * _KAPPA, 'behind')
        network.add_port(1, 0.6 * _KAPPA, 'next')
        network.add_port(2, 0.5 * _KAPPA, 'out')
        network.add_junction(('d1', 'd2'), isolator(loss=0.1))
        network.add_line('behind', 'd1', DelayLine(0.4, delay, omega0, 0.5))
        network.add_line('d2', 'next')
        return network

    one_way = chain(0.0)
    matrix = one_way.s_matrix(omega0)[0]
    add('diode_one_way', matrix[0, 1] == 0.0 and abs(matrix[1, 0]) > 0.1, value=abs(matrix[1, 0]))
    drive = np.array([1e-3, 0.5e-3j])
    steady = one_way.steady_state(drive, omega0)
    add('stability_without_delays', steady['stable'] is True)
    run = one_way.integrate(drive, omega0, 80.0 / _KAPPA, runs=2)
    _close(add, 'direct_joins_in_time', run['outputs'][-1], np.stack([matrix @ drive] * 2), _TIME_DOMAIN)

    # noise: S_aa = M + M^dag, and steps of any size that keep <a a^dag> = k_B T
    shares = (1.0, np.ones(3), np.ones(2))
    setup = _Setup(one_way, omega0, {}, shares)
    _close(add, 'fluctuation_dissipation', setup.s_aa, setup.m + np.conj(setup.m.T), _ROUND_OFF_Q)
    span = 3.0 / _KAPPA
    decay = _matrix_phi(-setup.m * span)[0]
    _close(add, 'thermal_state_kept', decay @ np.conj(decay.T) + _accumulated(setup.m, setup.s_aa, span), np.eye(3),
           _ROUND_OFF_Q)
    warm = chain(0.5 / _KAPPA).integrate([0.0, 0.0], omega0, 40.0 / _KAPPA, 2.0 / _KAPPA, runs=4000,
                                         temperature=300.0)['amplitudes'][-5:].reshape(-1, 3)
    _close(add, 'equipartition_with_diode', warm.T @ np.conj(warm) / (len(warm) * 300.0 * 1.380649e-23), np.eye(3),
           _NETWORK_EQUIPARTITION)

    # a bistable mode with a drive per run: the pulse of evolve, and the count of the states
    mode = KerrResonator(omega0, 0.2 * _KAPPA, 0.8 * _KAPPA, kerr=1e20)
    folds = mode.fold_powers(1.5 * _KAPPA)
    held = 0.5 * (folds['up'] + folds['down'])
    states = mode.steady_state(1.5 * _KAPPA, held)['amplitude']
    single = CircuitNetwork([omega0], mode.kappa_i, [mode.kerr])
    single.add_port(0, mode.kappa_e, 'p')

    def pulse(t):
        return np.sqrt(held + np.array([0.0, 6.0]) * folds['up'] * np.exp(-(t[:, None] * _KAPPA - 6.0) ** 2 / 2.0))

    times = np.linspace(0.0, 40.0, 41) / _KAPPA
    found = single.integrate({'p': pulse}, omega0 + 1.5 * _KAPPA, times[-1], times[1], [states[0]])
    _close(add, 'pulse_in_network', found['amplitudes'][:, :, 0], mode.evolve(
        times, wave=pulse, detuning=1.5 * _KAPPA, initial=states[0])['amplitude'], _KERR_TIME)
    counted = end_states(found['final'], {'lower': states[:1], 'upper': states[2:]})
    add('end_states', counted['state'].tolist() == [0, 1] and counted['undecided'] == 0, value=str(counted['counts']))
    _raises(add, 'refuses_gain', lambda: single.add_junction(('x',), [[1.1]]))


def _dispersive_run(line, omega0):
    from .network import CircuitNetwork
    network = CircuitNetwork([omega0, omega0], 0.1 * _KAPPA)
    network.add_bus(0, _KAPPA, ('a', 'b'))
    network.add_bus(1, _KAPPA, ('c', 'd'))
    network.add_line('b', 'c', line)
    return network.integrate([1e-3, 0.0], omega0, 10.0 / _KAPPA, 0.05 / _KAPPA)


def _check_fits(add, omega0):
    """fit_resonance on exact synthetic lines: complex side with background, Fano phase and reference delay;
    |S21|^2 side; |S11|^2 reflection (both regimes); |S21|^2 inline."""
    from .resonators import KerrResonator, fit_resonance
    omegas = omega0 + (np.linspace(-6.0, 6.0, 301) + 0.1234) * _KAPPA
    kappa_i, kappa_e, theta, delay = 0.35 * _KAPPA, 0.65 * _KAPPA, 0.25, 0.2 / _KAPPA
    kappa = kappa_i + kappa_e
    chi = 1.0 / (1j * (omegas - omega0) + 0.5 * kappa)
    background = 0.8 * np.exp(0.4j)
    data = background * (1.0 - 0.5 * kappa_e * np.exp(1j * theta) * chi) * np.exp(-1j * omegas * delay)
    fit = fit_resonance(omegas, data, 'side', delay=delay)
    _close(add, 'fit_complex_side', [(fit['omega0'] - omega0) / _KAPPA, fit['kappa'] / _KAPPA,
                                     fit['kappa_e'] / _KAPPA, fit['fano_phase']],
           [0.0, kappa / _KAPPA, kappa_e * math.cos(theta) / _KAPPA, theta], _FIT, scale=1.0,
           note='kappa_e = kappa_e cos(theta): the diameter-correction rule')
    fit = fit_resonance(omegas, np.abs(data) ** 2, 'side', fano=True)
    _close(add, 'fit_power_side_fano', [(fit['omega0'] - omega0) / _KAPPA, fit['kappa'] / _KAPPA,
                                        fit['kappa_e'] / _KAPPA, fit['fano_phase']],
           [0.0, kappa / _KAPPA, kappa_e * math.cos(theta) / _KAPPA, theta], _FIT, scale=1.0)
    side = KerrResonator(omega0, kappa_i, kappa_e, geometry='side').scattering(omegas - omega0)
    fit = fit_resonance(omegas, 0.81 * np.abs(side['S21']) ** 2, 'side')
    _close(add, 'fit_power_side', [fit['kappa_i'], fit['kappa_e']], [kappa_i, kappa_e], _FIT, scale=_KAPPA)
    reflection = KerrResonator(omega0, 0.25 * _KAPPA, 0.75 * _KAPPA).scattering(omegas - omega0)['S11']
    power = 0.7 * np.abs(reflection) ** 2
    over, under = (fit_resonance(omegas, power, 'reflection', regime=regime) for regime in ('over', 'under'))
    _close(add, 'fit_power_reflection', [over['kappa_e'], under['kappa_e']], [0.75 * _KAPPA, 0.25 * _KAPPA], _FIT,
           scale=_KAPPA, note='|S11|^2 cannot tell the regimes apart: both fits')
    _raises(add, 'fit_refuses_regime_free_reflection', lambda: fit_resonance(omegas, power, 'reflection'))
    transmission = KerrResonator(omega0, kappa_i, kappa_e, geometry='inline').scattering(omegas - omega0)['S21']
    fit = fit_resonance(omegas, np.abs(transmission) ** 2, 'inline')
    _close(add, 'fit_power_inline', [fit['kappa_i'], fit['kappa_e']], [kappa_i, kappa_e], _FIT, scale=_KAPPA)


# ---- envelopes ----
def check_circuit_envelope(add):
    """NLS split step: CW Kerr and dispersion phases (the exp(+j omega t) signs and the frequency-shift mapping),
    loss, the fundamental soliton over 5 L_D (shape, peak, phase, split-step order) and the N = 2 period."""
    from .envelope import (dispersion_length, fundamental_soliton, propagate, sech_pulse, soliton_period,
                           soliton_power, time_grid, wavenumber_kerr)
    beta2, gamma, t0 = -5e-20, 0.1, 2e-9             # s^2/m, 1/(W m), s: L_D = 80 m, P0 = 0.125 W
    # CW: a hardening line shift K' at v_g gives delta k = -K' W / v_g with W = P / v_g; the envelope phase -delta k z
    velocity, shift, power, length = 3000.0, 2e6, 0.3, 7.0     # m/s, rad/s per (J/m), W, m
    kerr_gamma = wavenumber_kerr(velocity, shift_per_line_energy=shift)
    _close(add, 'kerr_mapping', [kerr_gamma, wavenumber_kerr(frequency_gamma=shift / velocity ** 2)],
           -shift / velocity ** 2, _EXACT)
    cw = propagate(np.full(64, math.sqrt(power), dtype=complex), 1e-10, length, 10, beta2, kerr_gamma)['envelope']
    wavenumber_shift = -np.angle(cw / math.sqrt(power)) / length
    _close(add, 'cw_kerr_wavenumber', wavenumber_shift, -shift * (power / velocity) / velocity, _EXACT)
    times, spacing = time_grid(64, 64e-10)
    rate = 2.0 * math.pi * 3.0 / (64 * spacing)
    plane = propagate(np.exp(1j * rate * times), spacing, length, 10, 1e-18, 0.0)['envelope']
    _close(add, 'cw_dispersion_phase', plane, np.exp(1j * (rate * times - 0.5 * 1e-18 * rate * rate * length)), _EXACT,
           scale=1.0, note='k(omega0 + Omega) = k0 + k1 Omega + beta2 Omega^2 / 2')
    times, spacing = time_grid(1024, 40.0 * t0)
    pulse = sech_pulse(times, t0, soliton_power(t0, beta2, gamma))
    lossy = propagate(pulse, spacing, 30.0, 50, beta2, gamma, alpha=0.02)['envelope']
    _close(add, 'loss_energy', np.sum(np.abs(lossy) ** 2) / np.sum(np.abs(pulse) ** 2), math.exp(-0.02 * 30.0), _EXACT)

    # fundamental soliton over 5 L_D
    peak = soliton_power(t0, beta2, gamma)
    distance = 5.0 * dispersion_length(t0, beta2)
    exact = fundamental_soliton(times, distance, t0, beta2, gamma)
    errors = []
    for steps in (500, 1000):
        envelope = propagate(pulse, spacing, distance, steps, beta2, gamma)['envelope']
        errors.append(float(np.max(np.abs(envelope - exact))) / math.sqrt(peak))
    centre = times.size // 2
    _close(add, 'soliton_shape', np.abs(envelope), np.abs(exact), _SOLITON, scale=math.sqrt(peak))
    _close(add, 'soliton_peak_power', np.max(np.abs(envelope) ** 2), peak, _SOLITON)
    phase_error = float(np.angle(envelope[centre] / exact[centre]))
    add('soliton_phase', abs(phase_error) <= _SOLITON, error=phase_error, tolerance=_SOLITON,
        expected=-distance / (2.0 * dispersion_length(t0, beta2)), note='exp(j sign(beta2) z / (2 L_D)), rad')
    order = math.log2(errors[0] / errors[1]) if errors[1] > 0.0 else math.nan
    add('split_step_order', _SPLIT_ORDER[0] <= order <= _SPLIT_ORDER[1], value=order, errors=errors,
        bounds=list(_SPLIT_ORDER))

    # N = 2 returns at the soliton period
    second = sech_pulse(times, t0, 4.0 * peak)
    back = propagate(second, spacing, soliton_period(t0, beta2), 2000, beta2, gamma)['envelope']
    _close(add, 'second_order_period', np.abs(back) ** 2, np.abs(second) ** 2, _SECOND_ORDER, scale=4.0 * peak)
    _raises(add, 'refuses_dark_sign', lambda: soliton_power(t0, -beta2, gamma))
