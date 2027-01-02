"""
Open_sol example: a phonon diode, three drums whose electrodes change their voltage one after the other
=======================================================================================================

Three drums in a stretched film sit in a row between two guides, each 1 um above an electrode of its own. A voltage
pulls a drum down and lowers its pitch. All three voltages swing a little, each drum about a quarter of a swing ahead of
the drum on its left. A vibration that comes from the left passes, one from the right does not.

      guide  |neck|  drum  |neck|  drum  |neck|  drum  |neck|  guide        film, held along both sides
                     V(t)        V(t + T/4)    V(t + T/2)                   electrodes

Why it works: a drum whose pitch swings at the modulation frequency F turns part of a wave at f into two sidebands,
f - F and f + F, and the next drum turns part of these back into f. On this detour the wave picks up the phase between
the two voltages, with one sign from the left and the other sign from the right. So the direct wave and the detour add
up at the far end one way, and cancel the other way. The wave passes against the direction in which the voltages run.

The script
1. solves the three resonances of the film between two endless guides at three voltages. They give the frequency of each
   drum, its shift with the voltage, the coupling and the linewidth;
2. puts these numbers into a circuit of three resonators (open_sol.circuit.CircuitNetwork) and searches modulation
   frequency, voltages, phase step and carrier: 10000 designs in about 4 s;
3. runs the best one as a full membrane in time, with a wave from the left and with one from the right;
4. repeats that with the voltages held, and with all of them in step: both ways must then be equal. For this check the
   left and the right drum get different voltages, since in a symmetric row a mirror image makes them equal anyway;
5. takes bandwidth and tolerance from the circuit.

What to expect (run of this script, 22 s on one core)
-----------------------------------------------------
- At 3271 kHz, with the voltages swinging by 7.9 V at 99 kHz and 83 degrees from drum to drum, 97 % of the power passes
  from left to right (insertion loss 0.14 dB) and 0.1 % from right to left: a contrast of 30 dB at the carrier. The
  circuit says 95 % and 0.02 %.
- Both controls are equal both ways to 4 digits: 1.0007 with the voltages held (the 0.0007 too much is numerical
  error), 0.249 with them in step, where the rest goes into the sidebands.
- The contrast is above 20 dB over 20 kHz and above 10 dB over 59 kHz, of a linewidth of 157 kHz. With random errors of
  1 % on every voltage 9 of 10 devices keep 28 dB, with 3 % 18 dB. This is from the circuit; the membrane 10 kHz below
  and 8 kHz above the carrier gives 21 dB.
- The contrast is that of the power at the carrier. Of a wave from the right 28 % of the power still arrives at the left
  end, in the sidebands 99 kHz below and above the carrier, and 71 % goes back where it came from. A receiver that does
  not separate 99 kHz at 3.3 MHz sees a contrast of 5 dB only.
- The sources of the voltages lend the film 44 pJ and take it back in every modulation period, 400000 times the energy
  of the wave. The balance of their work is exact to 1e-6 only, so it does not show what they give to the wave. The
  powers do: they add up to 1.00 and 0.99 of what is sent in, so the electrodes add or take 1 % at most.
- Checks beside the script: with half the mesh size and the same voltages 0.962 and 0.004 pass (23 dB), so
  a real device needs its voltages trimmed. Twice as many time steps, longer runs, longer absorbers or a wave of 10 nm
  in place of 0.1 nm change the two numbers by 0.003 at most.
- The voltages reach 31.5 V. Pull-in is at 49 V, the same on all drums.

Assumed and left out: the metal coat (10 % of the mass), the stress of 1 GPa, no loss in the film and no gas (the guides
alone give the drums a Q of 21, so both matter little), no stretching of the film by its deflection (it raises the
frequencies by 0.1 % or less here), the field beside the electrodes (0.6 % of the force).

Why a script: a model file can sweep the direction and the phase of the membrane run, but not search the circuit that
picks the voltages, nor split the waves at the ends into carrier and sidebands.

Usage: python phonon_diode_modulated_drums.py
"""

import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from open_sol import api
from open_sol.circuit import CircuitNetwork
from open_sol.core.constants import TRIANGLE_MESH
from open_sol.model.schema import EIGENFREQUENCY_STUDY, TIME_DEPENDENT_STUDY
from open_sol.model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                                 SolverDefaultsSpec, StudySpec)

# Film: 50 nm silicon nitride stretched at 1 GPa, with a metal coat of a tenth of its mass so that it conducts (assumed)
TENSION = 1e9 * 50e-9                    # N/m
AREAL_DENSITY = 1.1 * 3100.0 * 50e-9     # kg/m^2
# Shape [m], held on all sides: a guide, then neck, drum, neck, drum, neck, drum, neck, and the guide again
WIDTH = 100e-6                           # of the drums
GUIDE_WIDTH, GUIDE_LENGTH = 150e-6, 50e-6
DRUMS = (95e-6, 100e-6, 95e-6)           # lengths
OUTER_NECK, INNER_NECK = (10e-6, 15e-6), (30e-6, 20e-6)      # length, and how far the frame reaches in on each side
GAP = 1e-6                               # from each drum to its electrode
MESH = WIDTH / 6.0
BIAS = 22.0                              # V, of the outer drums
SHIFT_VOLTAGES = (14.0, BIAS, 30.0)      # V, at which the resonances are solved
PERIODS = (24, 27, 30, 33, 36)           # periods of the vibration per period of the modulation, tried in the circuit
AMPLITUDE = 1e-10                        # m, of the incoming wave
SETTLE, STEPS = 100, 16                  # of a run in time: periods before the measurement, steps per period
RING_CELLS = 18                          # of the absorbers beyond both ends
WAVE_SPEED = math.sqrt(TENSION / AREAL_DENSITY)
CUT_OFF = WAVE_SPEED / (2.0 * GUIDE_WIDTH)                   # Hz, of the guide
NAMES = ('left', 'middle', 'right')
ENDS = {'left_end': 'x_lo', 'right_end': 'x_hi'}


# ---- the membrane ----
def membrane(study, gates, settings, *features, guide=GUIDE_LENGTH):
    """The lower half of the film (mirror line along the middle); gates: settings of the three electrodes;
    guide [m]: drawn at both ends."""
    edge, top = 0.5 * (GUIDE_WIDTH - WIDTH), 0.5 * GUIDE_WIDTH
    x, frame, drums = guide, [[guide, 0.0]], []
    for index, (length, depth) in enumerate((OUTER_NECK, INNER_NECK, INNER_NECK, OUTER_NECK)):
        frame += [[x, edge + depth], [x + length, edge + depth]]
        x += length
        if index < len(DRUMS):
            frame += [[x, edge], [x + DRUMS[index], edge]]
            drums.append({'x0': x, 'y0': edge, 'x1': x + DRUMS[index], 'y1': top})
            x += DRUMS[index]
    frame.append([x, 0.0])
    size = x + guide
    return ModelSpec(
        title='Phonon diode of three drums', domain=DomainSpec(size_x=size, size_y=top),
        geometry=[GeometrySpec('window', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': size, 'y1': top}),
                  GeometrySpec('frame', 'polygon', {'points': frame}),
                  GeometrySpec('film', 'difference', {'base': 'window', 'subtract': ['frame']}),
                  *(GeometrySpec(name, 'rectangle', drum) for name, drum in zip(NAMES, drums))],
        materials=[MaterialSpec('coated_nitride', selection=['film'], properties={
            'tension': TENSION, 'areal_density': AREAL_DENSITY, 'loss_factor': 0.0})],
        physics=[PhysicsSpec('film', 'membrane', settings=settings, features=[
            FeatureSpec('rim', 'clamped', ['y_lo', 'film.frame']), FeatureSpec('half', 'symmetry', ['y_hi']),
            *(FeatureSpec(f'gate_{name}', 'electrode', [name], {'gap': GAP, **gate})
              for name, gate in zip(NAMES, gates)),
            *features])],
        meshes=[MeshSpec(kind=TRIANGLE_MESH, mode='uniform', dx=MESH)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=study)


def run(spec):
    """Results of a model; its warnings are printed."""
    results = api.run(spec)
    for warning in results.warnings:
        print(f'warning: {warning}')
    return results


def chain(voltage):
    """(outer drum, middle drum, coupling) [Hz, complex: the imaginary part is the decay into the guides] with one
    voltage on all three electrodes, from the three resonances of the film between two endless guides.

    Three drums in a row, the outer ones alike: one resonance has the middle drum at rest, and is that of an outer drum
    (a). The other two are the roots of (f - a) (f - m) = 2 g^2, one on each side of it."""
    target = 1.84 * CUT_OFF
    ports = [FeatureSpec(name, 'port', [face], {'mode_count': 3}) for name, face in ENDS.items()]
    study = StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 3})
    # the film is flat again 200 um from the drums, as the port takes it
    with run(membrane(study, [{'bias_voltage': voltage}] * 3, {'target_frequency': target}, *ports,
                      FeatureSpec('modes', 'resonance_table'), guide=200e-6)) as results:
        rows = results.rows('film.modes')
    found = sorted((complex(row['frequency'], row['frequency_imag']) for row in rows), key=lambda value: value.real)
    if len(found) != 3 or abs(found[0] / target - 1.0) > 0.15 or abs(found[2] / target - 1.0) > 0.15:
        raise RuntimeError(f'the three resonances of the drums are not near {target:.4g} Hz at {voltage:g} V: {found}')
    low, outer, high = found
    middle = low + high - outer
    return outer, middle, np.sqrt(0.5 * (outer * middle - low * high))


def vibrate(carrier, periods, gates, from_left):
    """The membrane in time with a wave at `carrier` [Hz] sent in at one end. gates: (bias [V], alternating voltage [V],
    phase [rad]) of each electrode. Over the last modulation period: the powers out of both ends over the power sent in,
    {end: {order: power at carrier + order x modulation}}, the largest deflection [m], the work of the three voltage
    sources [J] in time and the energy sent in [J]."""
    period = 1.0 / carrier
    modulation = 2.0 * math.pi * carrier / periods
    settings = {'pml_x_lo': True, 'pml_x_hi': True, 'pml_cells': RING_CELLS, 'absorbing_reflection': 1e-3,
                'time_integration': 'newmark', 'time_step': period / STEPS, 'initial_state': 'static_equilibrium'}
    source = 'left_end' if from_left else 'right_end'
    ports = [FeatureSpec(name, 'time_domain_port', [face], {
        'mode_count': 1, 'incident_mode': int(name == source), 'amplitude': AMPLITUDE, 'carrier_frequency': carrier,
        'rise_time': 15.0 * period}) for name, face in ENDS.items()]
    electrodes = [{'bias_voltage': bias, 'ac_voltage': swing, 'time_function': f'cos({modulation!r}*t + ({phase!r}))'}
                  for bias, swing, phase in gates]
    study = StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': (SETTLE + periods) * period})
    with run(membrane(study, electrodes, settings, *ports)) as results:
        waves = {name: results.result('film', name) for name in ENDS}
        records = [results.result('film', f'gate_{name}')['series'] for name in NAMES]
    deflection = max(np.max(record['deflection'][-periods * STEPS:]) for record in records)
    work = np.sum([record['source_work'] for record in records], axis=0)[-periods * STEPS - 1:]
    last = slice(-periods * STEPS, None)         # one modulation period: every sideband is orthogonal there
    time = np.asarray(waves[source]['x'])[last]
    powers = {}
    for name, wave in waves.items():
        outgoing = np.asarray(wave['series']['outgoing_1'])[last]
        powers[name] = {}
        for order in range(-3, 4):
            ratio = 1.0 + order / periods
            flow = ratio * math.sqrt(((ratio * carrier) ** 2 - CUT_OFF ** 2) / (carrier ** 2 - CUT_OFF ** 2))
            size = 2.0 * abs(np.mean(outgoing * np.exp(-2j * math.pi * ratio * carrier * time))) / AMPLITUDE
            powers[name][order] = flow * size ** 2
    sent = float(np.mean(np.asarray(waves[source]['series']['incident_power'])[last])) * periods * period
    return powers, deflection, work - work[0], sent


# ---- the circuit ----
class Circuit:
    """Three resonators in a row between two guides, with the frequencies, rates and shifts of the membrane."""

    def __init__(self, voltages, solutions):
        outer, middle, coupling = np.array(solutions).T                 # [Hz], per voltage
        square = np.square(voltages)
        self.outer, self.middle = (np.polyfit(square, row.real, len(square) - 1) for row in (outer, middle))
        at = list(voltages).index(BIAS)
        self.width = 4.0 * math.pi * outer[at].imag                     # rad/s: energy decay of an outer drum
        self.centre = float(np.polyval(self.outer, BIAS ** 2))          # Hz
        rate = 2.0 * math.pi * coupling[at].real
        self.network = CircuitNetwork([2.0 * math.pi * self.centre] * 3, 0.0, None, [(0, 1, rate), (1, 2, rate)])
        # The guide also reaches the middle drum, past the outer one, `past` times as strongly in amplitude: that is the
        # imaginary part of the coupling. As a circuit: a T-piece S = 1 - 2 v v^T from the guide to both drums
        self.past = coupling[at].imag / outer[at].imag
        v = np.array([1.0, 1.0, self.past]) / math.sqrt(2.0 + self.past ** 2)
        for name, mode in zip(ENDS, (0, 2)):
            self.network.add_port(mode, self.width, f'{name}_outer')
            self.network.add_port(1, self.width, f'{name}_middle')
            self.network.add_junction((name, f'{name}_a', f'{name}_b'), np.eye(3) - 2.0 * np.outer(v, v))
            self.network.add_line(f'{name}_a', f'{name}_outer')
            self.network.add_line(f'{name}_b', f'{name}_middle')

    def transmission(self, carrier, periods, biases, swings, phases):
        """Power at the carrier to the right and to the left, (runs,) each. carrier [Hz]: (runs,), others (runs, 3)."""
        runs, samples = len(carrier), 32
        reference = float(np.mean(carrier))
        modulation = 2.0 * math.pi * reference / periods                # one for all: the carriers differ little

        def shift(mode):
            law = self.middle if mode == 1 else self.outer

            def detuning(time):
                angle = modulation * np.asarray(time)[:, None] + phases[None, :, mode]
                voltage = biases[None, :, mode] + swings[None, :, mode] * np.cos(angle)
                moved = np.polyval(law, voltage ** 2) - self.centre - (carrier - reference)
                return 2.0 * math.pi * np.concatenate([moved, moved], axis=1)
            return detuning

        from_left = np.repeat([1.0, 0.0], runs)[None]
        step = periods / reference / samples
        count = samples * (math.ceil(SETTLE / periods) + 1)
        found = self.network.integrate({'left_end': from_left, 'right_end': 1.0 - from_left},
                                       2.0 * math.pi * reference, count * step, step, runs=2 * runs,
                                       shifts={mode: shift(mode) for mode in range(3)})
        ends = self.network.ports
        wave = np.mean(found['outputs'][-samples:], axis=0)
        return np.abs(wave[:runs, ends.index('right_end')]) ** 2, np.abs(wave[runs:, ends.index('left_end')]) ** 2


def settings_of(designs):
    """(carrier [Hz], biases, alternating voltages, phases) for Circuit.transmission of designs (runs, 4): carrier [Hz],
    bias of the middle drum [V], alternating voltage [V], phase step [rad]."""
    carrier, middle, swing, phase = designs.T
    return (carrier, np.stack([np.full_like(middle, BIAS), middle, np.full_like(middle, BIAS)], axis=1),
            np.repeat(swing[:, None], 3, axis=1), phase[:, None] * np.arange(3))


def choose(circuit, periods, generator):
    """Best design of the circuit at one modulation frequency: random ones, each time closer around the best."""
    width = circuit.width / (2.0 * math.pi)
    low = np.array([circuit.centre - width, 20.0, 5.0, math.radians(40.0)])
    high = np.array([circuit.centre + width, 30.0, 12.0, math.radians(130.0)])
    best, span = 0.5 * (low + high), high - low
    for _ in range(4):
        trial = np.clip(best + span * (generator.random((500, 4)) - 0.5), low, high)
        trial[0] = best
        carrier, *voltages = settings_of(trial)
        forward, back = circuit.transmission(carrier, periods, *voltages)
        index = int(np.argmax(forward - 10.0 * back))
        best, span = trial[index], 0.35 * span
    return best, float(forward[index]), float(back[index])


def main():
    solutions = [chain(voltage) for voltage in SHIFT_VOLTAGES]
    print('1. Three coupled drums, from the resonances of the film [kHz]\n')
    print(f'{"voltage":>9} {"outer drum":>12} {"middle drum":>12} {"coupling":>10} {"linewidth":>10}')
    for voltage, (outer, middle, coupling) in zip(SHIFT_VOLTAGES, solutions):
        print(f'{voltage:7.0f} V {outer.real * 1e-3:12.1f} {middle.real * 1e-3:12.1f} {coupling.real * 1e-3:10.1f} '
              f'{2e-3 * outer.imag:10.1f}')
    circuit = Circuit(SHIFT_VOLTAGES, solutions)
    print(f'the guides reach past the outer drums to the middle one with {circuit.past:.2f} of the amplitude')

    print('\n2. Best design of the circuit at each modulation frequency\n')
    print(f'{"modulation":>11} {"carrier":>11} {"middle bias":>12} {"alternating":>12} {"phase step":>11} '
          f'{"forward":>9} {"back":>8}')
    generator = np.random.default_rng(1)
    found = []
    for periods in PERIODS:
        best, forward, back = choose(circuit, periods, generator)
        found.append((forward - 10.0 * back, periods, best))
        print(f'{best[0] / periods * 1e-3:7.1f} kHz {best[0] * 1e-3:7.1f} kHz {best[1]:10.1f} V {best[2]:10.1f} V '
              f'{math.degrees(best[3]):7.0f} deg {forward:9.3f} {back:8.4f}')
    _, periods, best = max(found, key=lambda entry: entry[0])
    carrier, middle, swing = round(float(best[0]), -2), round(float(best[1]), 1), round(float(best[2]), 1)
    phase = math.radians(round(math.degrees(best[3])))
    design = np.array([carrier, middle, swing, phase])

    def circuit_at(designs):
        frequencies, *voltages = settings_of(designs)
        return circuit.transmission(frequencies, periods, *voltages)

    print(f'\n3. The membrane in time: {carrier * 1e-3:.1f} kHz, modulation {carrier / periods * 1e-3:.1f} kHz, '
          f'bias {BIAS:g} / {middle:g} / {BIAS:g} V, {swing:g} V alternating, {math.degrees(phase):.0f} deg per drum\n')
    gates = [(bias, swing, index * phase) for index, bias in enumerate((BIAS, middle, BIAS))]
    print(f'{"power out at the far end / in":>34} {"carrier":>9} {"-1":>7} {"+1":>7} {"all":>7} {"reflected":>10}   '
          'circuit, carrier')
    carried = {}
    for name, from_left, expected in zip(('left to right', 'right to left'), (True, False), circuit_at(design[None])):
        powers, deflection, work, sent = vibrate(carrier, periods, gates, from_left)
        near, far = (powers[end] for end in (ENDS if from_left else reversed(ENDS)))
        carried[name] = far[0]
        print(f'{name:>34} {far[0]:9.4f} {far[-1]:7.4f} {far[1]:7.4f} {sum(far.values()):7.3f} '
              f'{sum(near.values()):10.3f}   {expected[0]:.4f}')
    print(f'insertion loss {-10.0 * math.log10(carried["left to right"]):.2f} dB, contrast at the carrier '
          f'{10.0 * math.log10(carried["left to right"] / carried["right to left"]):.0f} dB')
    print(f'the electrodes pull the film down by up to {deflection * 1e9:.0f} nm of the {GAP * 1e6:g} um gap. In one '
          f'modulation period their sources\ngive {np.ptp(work) * 1e12:.0f} pJ and take the same back (to '
          f'{abs(work[-1]) / np.ptp(work):.0e} of it); the wave brings {sent * 1e12:.1g} pJ')

    print('\n4. Controls: left drum 1.5 V higher, right one 1.5 V lower (no mirror image makes both ways equal)\n')
    for title, size in (('voltages held', 0.0), ('voltages in step', swing)):
        gates = [(bias, size, 0.0) for bias in (BIAS + 1.5, middle, BIAS - 1.5)]
        forward, back = (vibrate(carrier, periods, gates, from_left)[0][end][0]
                         for from_left, end in ((True, 'right_end'), (False, 'left_end')))
        print(f'{title:>34}: carrier left to right {forward:.5f}, right to left {back:.5f}')

    print('\n5. Bandwidth and tolerance, from the circuit\n')
    offsets = np.linspace(-0.5, 0.5, 401) * circuit.width / (2.0 * math.pi)
    forward, back = circuit_at(design + offsets[:, None] * np.array([1.0, 0.0, 0.0, 0.0]))
    for limit in (10.0, 20.0):
        good = offsets[forward > 10.0 ** (0.1 * limit) * back] * 1e-3
        print(f'contrast above {limit:g} dB from {good.min():+.1f} to {good.max():+.1f} kHz about the carrier')
    frequencies, biases, swings, phases = settings_of(np.repeat(design[None], 1000, axis=0))
    for error in (0.01, 0.03):
        biased, swung = (volts * (1.0 + error * generator.standard_normal(volts.shape)) for volts in (biases, swings))
        forward, back = circuit.transmission(frequencies, periods, biased, swung, phases)
        print(f'random errors of {100.0 * error:g} % on all six voltages: 9 of 10 devices keep '
              f'{np.quantile(10.0 * np.log10(forward / back), 0.1):.0f} dB or more')


if __name__ == '__main__':
    argparse.ArgumentParser(description='Phonon diode: three drums with modulated electrodes').parse_args()
    main()
