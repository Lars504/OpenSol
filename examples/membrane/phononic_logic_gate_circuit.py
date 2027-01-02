"""
Open_sol example: logic gates and a majority vote from vibrating membranes (open_sol.circuit.CircuitNetwork)
============================================================================================================

A tensioned membrane gets stiffer when it stretches. Driven a little above its resonance it has two stable states, quiet
and loud, and a strong enough wave switches it from quiet to loud. That makes it a gate: two input waves meet in a
combiner, and the membrane goes loud only if their sum is above its threshold. No field solve: the membranes, guides,
combiners and diodes are a circuit of coupled modes, on the CPU.

     A --\\                                    gate 1 --diode--\\
          combiner -- gate --diode--> next     gate 2 --diode-- combiner -- voter --> result
     B --/                                    gate 3 --diode--/

The script
1. finds the input powers for which one membrane is an AND gate and an OR gate, from runs in time of all four inputs at
   41 powers, next to the closed formula of its switching power;
2. shows why a diode belongs between two stages: without one, the wave that the next membrane sends back shifts the
   switching power of the gate;
3. gives the same inputs to three gates and lets a fourth membrane, the voter, go loud when two or more of them are. All
   membranes, guides and drives get random errors; the share of wrong results of one gate stands beside those of two
   gates at once and of the voter;
4. raises the temperature until thermal noise alone makes errors.

Why three votes into one membrane and not three membranes that hold each other: there strength and phase of every
coupling must be set so that two loud membranes lift the third, while a single loud one falls back. The voter only needs
waves in step, one vote brings a sixth of the power of two, and a single membrane is left to be tuned well.

What to expect (run of this script, about 12 s)
-----------------------------------------------
- AND works from 2.6 to 9.8 nW per input, OR from 10.4 nW on. The formula says 2.9 to 11.7 nW for a drive that rises
  slowly; a wave that starts at once makes the membrane overshoot and switches it at 10 to 16 % less.
- The switching power of 5.83 nW moves to 3.3 to 6.5 nW when the next membrane follows without a diode, depending on the
  length of the guide between them.
- With resonances that miss their frequency by 0.3 linewidths one gate is wrong in 4.4 +- 0.3 % of the runs, two gates
  of three at once in 0.9 +- 0.3 %. A voter made as badly gives 2.4 +- 0.4 %: it then decides the result. One that was
  tuned to 0.1 linewidths gives 0.9 +- 0.3 %, all that the vote can gain.
- Thermal noise at 300 K flips nothing in 0.13 s: a loud membrane holds 3e9 k_B T. Errors begin near 2e10 K. It matters
  only within a tiny distance of the switching point, or for membranes that switch at a billionth of this energy.

The numbers of the membrane (1 MHz, 6 ng, Q) are typed, typical of a 0.4 mm drum of silicon nitride; the stiffening is a
hand estimate for it, (3 pi^2 / 32) E / ((1 - nu^2) sigma L^2) with E / sigma = 250 and L = 0.4 mm. In place of it a row
of the resonance_table of a membrane model goes into KerrResonator.from_resonance_row (needs sheet_youngs_modulus). The
errors of fabrication are assumed. The diode is ideal: nothing here says how to build it.

Usage: python phononic_logic_gate_circuit.py [--runs 1200] [--seed 1]
"""

import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from open_sol.circuit import (CircuitNetwork, DelayLine, KerrResonator, end_states, isolator, kerr_from_coefficient,
                              modal_amplitude, y_splitter)
from open_sol.core.constants import K_B

OMEGA0 = 2.0 * math.pi * 1e6             # rad/s
MODAL_MASS = 6e-12                       # kg
STIFFENING = 1.5e9                       # 1/m^2: f = f0 (1 + c amplitude^2)
INTERNAL_Q, GUIDE_Q = 1e5, 4e4           # loss in the film, and into each of the two guides
DETUNING = 2.0                           # drive above the resonance of the gates, in linewidths
TEMPERATURE = 300.0                      # K
# Errors (standard deviations): resonance frequency in linewidths, rates and stiffening, drive power and phase
FREQUENCY_ERROR, FILM_ERROR, DRIVE_ERROR, PHASE_ERROR = 0.3, 0.03, 0.05, 0.1
TRIMMED = 0.1                            # frequency error of a voter that was tuned after fabrication, in linewidths
DURATION, SETTLE = 50.0, 20.0            # of a run, in 1 / linewidth
INPUTS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
STATES = ('quiet', 'loud')


def membrane(detuning):
    """A membrane between two guides; the carrier is `detuning` linewidths above its resonance."""
    return KerrResonator(OMEGA0, OMEGA0 / INTERNAL_Q, OMEGA0 / GUIDE_Q,
                         kerr_from_coefficient(OMEGA0, STIFFENING, MODAL_MASS), 'two_port', OMEGA0 / GUIDE_Q), detuning


def state(design, power):
    """Amplitude of the loudest state at a drive power [W] (the only one where there is no second)."""
    resonator, detuning = design
    return resonator.steady_state(detuning * resonator.kappa, power)['amplitude'][2]


def quiet_state(design, power):
    resonator, detuning = design
    return resonator.steady_state(detuning * resonator.kappa, power)['amplitude'][0]


def switching_power(design):
    resonator, detuning = design
    return float(resonator.fold_powers(detuning * resonator.kappa)['up'])


def carrier(design):
    resonator, detuning = design
    return resonator.omega0 + detuning * resonator.kappa


def add_gate(network, mode, design, name):
    """Guides of a membrane and the combiner of its two inputs: channels A, B and out, each with `name` behind."""
    resonator, _ = design
    network.add_port(mode, resonator.kappa_e, f'front{name}')
    network.add_port(mode, resonator.kappa_out, f'out{name}')
    network.add_junction((f'sum{name}', f'A{name}', f'B{name}'), y_splitter())
    network.add_line(f'sum{name}', f'front{name}')


def voter_for(gate, level):
    """The voter: a membrane whose switching power is in the middle (geometric) between one and two votes."""
    resonator, _ = gate
    loud, quiet = state(gate, 2.0 * level), quiet_state(gate, 0.5 * level)
    votes = [resonator.kappa_out * abs(n * loud + (3 - n) * quiet) ** 2 / 3.0 for n in range(4)]
    target = math.sqrt(max(votes[:2]) * votes[2])
    low, high = 0.87, 3.0                       # detunings; two states exist above sqrt(3) / 2
    while high - low > 1e-12:
        middle = 0.5 * (low + high)
        low, high = (middle, high) if switching_power(membrane(middle)) < target else (low, middle)
    return membrane(low), votes


def truth_tables(gate):
    """One gate at all four inputs and many input powers, all at once in time: the powers where it is AND and OR."""
    resonator, _ = gate
    levels = switching_power(gate) * np.geomspace(0.4, 4.0, 41)
    network = CircuitNetwork([resonator.omega0], resonator.kappa_i, [resonator.kerr])
    add_gate(network, 0, gate, '')
    waves = np.sqrt(np.repeat(levels, 4))[:, None] * np.tile(INPUTS, (levels.size, 1))      # (runs, A and B)
    found = network.integrate({'A': waves[None, :, 0], 'B': waves[None, :, 1]}, carrier(gate),
                              DURATION / resonator.kappa, settle=SETTLE / resonator.kappa)
    amplitude = np.abs(found['settled'][:, 0]).reshape(levels.size, 4)
    loud = amplitude > 0.5 * np.abs([state(gate, 2.0 * level) for level in levels])[:, None]
    print('1. One gate\n')
    print(f'{"input power [nW]":>17} {"00":>7} {"01":>7} {"10":>7} {"11":>7}   amplitude [nm] of the membrane')
    for row in (4, 16, 36):
        sizes = modal_amplitude(amplitude[row] ** 2, MODAL_MASS, resonator.omega0) * 1e9
        kind = {(False, False, False, True): 'AND', (False, True, True, True): 'OR'}.get(tuple(loud[row]), 'no gate')
        print(f'{levels[row] * 1e9:17.2f} ' + ' '.join(f'{size:7.0f}' for size in sizes) + f'   {kind}')
    both, one = loud[:, 3] & ~loud[:, :3].any(axis=1), loud[:, 1:].all(axis=1) & ~loud[:, 0]
    fold = switching_power(gate)
    print(f'\nAND from {levels[both].min() * 1e9:.2f} to {levels[both].max() * 1e9:.2f} nW per input, OR from '
          f'{levels[one].min() * 1e9:.2f} nW on (steps of 6 %)')
    print(f'closed formula, power raised slowly: {0.5 * fold * 1e9:.2f} to {2.0 * fold * 1e9:.2f} nW, and above: half '
          f'and twice the switching power {fold * 1e9:.2f} nW')
    print(f'an AND gate at {fold * 1e9:.2f} nW allows its drive a factor of {fold / levels[both].min():.1f} down and '
          f'{levels[both].max() / fold:.1f} up\n')


def next_stage(gate, voter):
    """Switching power of a gate whose output goes to another membrane, with and without a diode."""
    resonator, _ = gate
    fold = switching_power(gate)
    print('2. Switching power of the gate with a next membrane behind it\n')
    for name, phase in (('diode', None), ('direct, 1/8 wavelength', 0.25 * math.pi),
                        ('direct, 1/4 wavelength', 0.5 * math.pi), ('direct, 3/8 wavelength', 0.75 * math.pi)):
        network = CircuitNetwork([resonator.omega0, carrier(gate) - voter[1] * resonator.kappa], resonator.kappa_i,
                                 [resonator.kerr] * 2)
        network.add_port(0, resonator.kappa_e, 'in')
        network.add_port(0, resonator.kappa_out, 'out')
        network.add_port(1, resonator.kappa_e, 'next')
        network.add_port(1, resonator.kappa_out, 'end')
        if phase is None:
            network.add_junction(('from', 'to'), isolator())
            network.add_line('out', 'from')
            network.add_line('to', 'next')
        else:
            network.add_line('out', 'next', DelayLine(phase, 0.0, carrier(gate)))   # short: a phase, no delay
        curve = network.continuation([math.sqrt(0.01 * fold), 0.0], carrier(gate), stop=8.0 * fold)
        print(f'{name:>34}: {curve["folds"][0]["parameter"] * 1e9:6.2f} nW')
    print(f'{"alone":>34}: {fold * 1e9:6.2f} nW\n')


def majority(gate, voter, votes, level, runs, seed):
    """Three gates with the same inputs and a voter: errors of one gate and of the vote."""
    resonator, _ = gate
    width = resonator.kappa
    network = CircuitNetwork([resonator.omega0] * 3 + [carrier(gate) - voter[1] * width], resonator.kappa_i,
                             [resonator.kerr] * 4)
    third = 1.0 / math.sqrt(3.0)
    combiner = np.zeros((4, 4))
    combiner[0, 1:] = combiner[1:, 0] = third       # three waves in step add up, the rest is absorbed
    network.add_junction(('votes', 'vote1', 'vote2', 'vote3'), combiner)
    for mode, name in enumerate('123'):
        add_gate(network, mode, gate, name)
        network.add_junction((f'from{name}', f'to{name}'), isolator())
        network.add_line(f'out{name}', f'from{name}')
        network.add_line(f'to{name}', f'vote{name}')
    network.add_port(3, resonator.kappa_e, 'voter')
    network.add_port(3, resonator.kappa_out, 'result')
    network.add_line('votes', 'voter')

    pattern = np.arange(runs) % 4
    bits = INPUTS[pattern]
    waves = math.sqrt(level) * bits[None]
    drive = {f'{letter}{name}': waves[..., column] for name in '123' for column, letter in enumerate('AB')}
    expected = bits.all(axis=1).astype(int)
    gate_states = {'quiet': [quiet_state(gate, 0.5 * level)], 'loud': [state(gate, 2.0 * level)]}
    voter_states = {'quiet': [quiet_state(voter, max(votes[:2]))], 'loud': [state(voter, votes[3])]}

    def wrong(temperature, variation):
        """(runs, 3 gates and voter) wrong or undecided."""
        found = network.integrate(drive, carrier(gate), DURATION / width, runs=runs, variation=variation,
                                  temperature=temperature, settle=SETTLE / width, seed=seed, record_every=200)
        digits = [end_states(found['settled'][:, [mode]], states)['state']
                  for mode, states in zip(range(4), [gate_states] * 3 + [voter_states])]
        return np.stack(digits, axis=1) != expected[:, None]

    def line(name, failed):
        share = float(np.mean(failed))
        error = math.sqrt(share * (1.0 - share) / failed.size) if 0.0 < share < 1.0 else 1.0 / failed.size
        print(f'{name:>34}: {100.0 * share:6.2f} +- {100.0 * error:.2f} %')

    print(f'3. Three AND gates and a voter, {runs} runs at {TEMPERATURE:g} K, {level * 1e9:.2f} nW per input\n')
    print(f'threshold of the voter {switching_power(voter) * 1e9:.2f} nW; 0, 1, 2, 3 votes bring '
          + ', '.join(f'{vote * 1e9:.2f}' for vote in votes) + ' nW')
    perfect = wrong(TEMPERATURE, None)
    print(f'\nperfect membranes and drives, noise only: {np.count_nonzero(perfect)} errors in {perfect.size} results')
    print(f'random errors: frequency {FREQUENCY_ERROR:g} linewidths ({FREQUENCY_ERROR * width / OMEGA0:.1g} of it), '
          f'rates and stiffening {100.0 * FILM_ERROR:g} %,\ndrive amplitude {100.0 * DRIVE_ERROR:g} %, phase '
          f'{PHASE_ERROR:g} rad')
    for voter_error, name in ((FREQUENCY_ERROR, 'made like the gates'), (TRIMMED, f'tuned to {TRIMMED:g} linewidths')):
        variation = network.spread(runs, seed, kappa_i=FILM_ERROR, kappa_e=FILM_ERROR, kerr=FILM_ERROR,
                                   frequencies=np.array([FREQUENCY_ERROR] * 3 + [voter_error]) * width / OMEGA0,
                                   drive_amplitude=DRIVE_ERROR, drive_phase=PHASE_ERROR)
        failed = wrong(TEMPERATURE, variation)
        if voter_error == FREQUENCY_ERROR:           # the gates are the same in both runs: the same seed
            shares = [float(np.mean(failed[pattern == which, :3])) for which in range(4)]
            line('one gate', failed[:, :3])
            print(f'{"per input 00, 01, 10, 11":>34}: ' + ', '.join(f'{100.0 * share:.1f} %' for share in shares))
            line('two or more gates of three', np.count_nonzero(failed[:, :3], axis=1) >= 2)
            print(f'{"3 p^2 - 2 p^3 of each input":>34}: '
                  f'{100.0 * np.mean([3.0 * p ** 2 - 2.0 * p ** 3 for p in shares]):6.2f} %')
        line(f'voter {name}', failed[:, 3])


def noise(gate, level, seed):
    """Temperature at which thermal noise alone makes errors in one gate."""
    resonator, _ = gate
    loud = abs(state(gate, 2.0 * level)) ** 2
    print('\n4. Thermal noise alone\n')
    print(f'a loud membrane stores {loud:.2g} J = {loud / (K_B * TEMPERATURE):.2g} k_B T at {TEMPERATURE:g} K; it '
          f'swings {modal_amplitude(loud, MODAL_MASS, OMEGA0) * 1e9:.0f} nm,\nthe noise moves it by '
          f'{modal_amplitude(K_B * TEMPERATURE, MODAL_MASS, OMEGA0) * 1e12:.1f} pm')
    network = CircuitNetwork([resonator.omega0], resonator.kappa_i, [resonator.kerr])
    add_gate(network, 0, gate, '')
    states = {'quiet': [quiet_state(gate, 0.5 * level)], 'loud': [state(gate, 2.0 * level)]}
    runs = 1000
    for temperature in (TEMPERATURE, 1e10, 2e10, 4e10):
        found = network.integrate({'A': math.sqrt(level)}, carrier(gate), DURATION / resonator.kappa, runs=runs,
                                  temperature=temperature, settle=SETTLE / resonator.kappa, seed=seed,
                                  record_every=200)
        counts = end_states(found['settled'], states)
        print(f'{temperature:10.3g} K: input 01 read as 1 in {100.0 * counts["fractions"]["loud"]:5.1f} +- '
              f'{100.0 * counts["errors"]["loud"]:.1f} % of {runs} runs')


def main(runs, seed):
    gate = membrane(DETUNING)
    level = switching_power(gate)                # of one input: half of it is below, twice of it above the threshold
    voter, votes = voter_for(gate, level)
    truth_tables(gate)
    next_stage(gate, voter)
    majority(gate, voter, votes, level, runs, seed)
    noise(gate, level, seed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Logic gates and a majority vote from vibrating membranes')
    parser.add_argument('--runs', type=int, default=1200, help='runs with random errors (default 1200)')
    parser.add_argument('--seed', type=int, default=1, help='of the random numbers (default 1)')
    arguments = parser.parse_args()
    main(arguments.runs, arguments.seed)
